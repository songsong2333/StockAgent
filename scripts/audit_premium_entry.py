#!/usr/bin/env python
"""溢价入场定价口径审计 —— 回答「目标买入价为什么买不到, 应该改成什么」。

问题陈述
--------
现行口径:  target_price = fair × (1 + premium_block),  premium_block = 3%
           (config/nasdaq_pool.yaml: premium_block: 0.03)
但这套参数是在 **溢价几乎不存在的 2014-2023 regime** 校准出来的。
2025-2026 溢价常态 5%~15%, 于是 target 长期低于市价 → 限价单永不成交 →
"定投"变成了"永远不投"。

本脚本要回答的是: 在**事实溢价水平**上, 目标价该定在哪里?

方法(刻意保守, 宁可低估成交率)
------------------------------
1. 只用 `date <= T-1` 的数据计算 target_price(T) —— 无未来函数。
2. 成交判定用**真实日线最低价**, 不用收盘价近似:
       成交 ⟺ min(low[T .. T+k]) <= target_price(T)
   限价买单只要市场触及该价即成交, 日线 low 是最低成交价, 这是最贴近实盘的判据。
3. 成本口径: 成交时**实际付出的溢价** = target_price / fair(成交日) - 1,
   而不是 target 里那个名义值 —— 因为 fair 每天都在变, 挂单价固定而净值在动。
4. 对照基准: 「每日无条件按市价买」付出的平均溢价。任何规则必须证明自己
   比"闭眼买"更便宜, 否则不如直接买。

用法
----
    .venv/bin/python scripts/audit_premium_entry.py
    .venv/bin/python scripts/audit_premium_entry.py --codes 513110,513100 --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PREMIUM_HIST = ROOT / "data" / "nasdaq" / "premium_hist.parquet"
ETF_DIR = ROOT / "data" / "nasdaq"

# 近 regime 的起点: 2024 起高溢价天数占比开始上台阶, 2025-2026 成为常态
RECENT_FROM = "2025-01-01"


# ------------------------------------------------------------------ 数据装载
def load_etf(code: str) -> pd.DataFrame:
    """ETF 日线(OHLC)。date/code 归一化后按日期升序。"""
    p = ETF_DIR / f"etf_{code}.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p)
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def build_frame(code: str) -> pd.DataFrame:
    """把 [fair, close, low] 拼在一张表上。

    fair(T) 由回填估计器反解:  premium(T) = price(T)/fair(T) - 1
        ⟹  fair(T) = price(T) / (1 + premium(T))
    premium_hist 的 premium 只用了 nav(≤T-2) 与美股场次(≤T-1), 所以在 T 日可得。
    """
    ph = pd.read_parquet(PREMIUM_HIST)
    ph["date"] = pd.to_datetime(ph["date"])
    ph = ph[ph["code"] == code].sort_values("date")
    if ph.empty:
        return pd.DataFrame()
    etf = load_etf(code)
    if etf.empty:
        return pd.DataFrame()
    d = ph[["date", "price", "premium"]].merge(
        etf[["date", "low", "close", "high"]], on="date", how="inner")
    d = d[d["premium"].between(-0.5, 1.0)].dropna()
    d["fair"] = d["price"] / (1.0 + d["premium"])
    d = d.reset_index(drop=True)
    d.attrs["code"] = code
    return d


# ------------------------------------------------------------------ 候选口径
@dataclass
class Rule:
    """一个定价口径。fn(d, i) -> 目标溢价(相对 fair 的加价), 只能用 <= i-1 的行。"""
    key: str
    label: str
    fn: Callable[[pd.DataFrame, int], Optional[float]]


# 所有用窗口的口径都要求同一最小样本数 —— 否则不同口径会在不同的日子集合上
# 被评估, 得到的"成交率"互相不可比(踩过: 两个数学上等价的口径算出 56% vs 61%)。
MIN_SAMPLE = 40


def _win(d: pd.DataFrame, i: int, w: int) -> Optional[pd.Series]:
    """严格不含当日的近 w 日溢价窗口。"""
    s = pd.to_numeric(d["premium"].iloc[max(0, i - w):i], errors="coerce").dropna()
    return s if len(s) >= MIN_SAMPLE else None


def _fixed(v: float) -> Callable:
    return lambda d, i: v


def _roll_pct(q: float, w: int) -> Callable:
    def f(d: pd.DataFrame, i: int):
        s = _win(d, i, w)
        return None if s is None else float(s.quantile(q))
    f.prepare = lambda d: d['premium'].rolling(w, min_periods=MIN_SAMPLE, closed='left').quantile(q).to_numpy()
    return f


def _roll_median_minus(delta: float, w: int) -> Callable:
    def f(d: pd.DataFrame, i: int):
        s = _win(d, i, w)
        return None if s is None else float(s.median()) - delta
    f.prepare = lambda d: (d['premium'].rolling(w, min_periods=MIN_SAMPLE, closed='left').median() - delta).to_numpy()
    return f


def _roll_mean_minus_kstd(k: float, w: int) -> Callable:
    def f(d: pd.DataFrame, i: int):
        s = _win(d, i, w)
        return None if s is None else float(s.mean() - k * s.std())
    def prepare(d):
        roll = d['premium'].rolling(w, min_periods=MIN_SAMPLE, closed='left')
        return (roll.mean() - k * roll.std()).to_numpy()
    f.prepare = prepare
    return f


def _prev_minus(delta: float) -> Callable:
    def f(d: pd.DataFrame, i: int):
        return float(d["premium"].iloc[i - 1]) - delta if i >= 1 else None
    return f


class _RegimeSnapshot(dict):
    """只读约定的审计快照；pandas 切片复制 attrs 时共用它。"""
    def __deepcopy__(self, memo):
        return self


def prepare_regimes(d, cfg, batch=None):
    """候选规则与组合回测共用的内存 regime 快照。"""
    from strategy.nasdaq_regime_batch import PremiumRegimeBatch
    batch = batch or PremiumRegimeBatch(cfg)
    d.attrs['regimes'] = _RegimeSnapshot({
        w: dict(zip(d.date, batch.series(d.attrs['code'], d.date, window=w)))
        for w in (60, 120)
    })
    return batch


def regime_at(d: pd.DataFrame, i: int, w: int) -> Optional[tuple]:
    rg = d.attrs['regimes'][w].get(d.iloc[i]['date'])
    return None if rg is None else (rg['anchor'], rg['sigma'])


def _anchor_qsigma_gapcap(q: float, w: int, gap: float) -> Callable:
    """目标溢价 = max(anchor + q·σ, 当时溢价 − gap)  —— 带【可成交带宽】的口径。

    gap 的作用: 溢价的绝对位置会漂移, 但"挂单价距现价多远"直接决定能不能成交。
    当溢价相对常态暴涨时, 死守 anchor 会算出永远够不到的价格 —— 这正是
    "在事实溢价上博弈"要避免的。所以加一条硬性的可成交带宽:
    宁可少赚一点折扣, 也不发出一个不可能成交的价。

    gap 取当时(决策时点可得)的溢价, 不是当日溢价 —— 无未来函数。
    """
    def f(d: pd.DataFrame, i: int):
        r = regime_at(d, i, w)
        if r is None:
            return None
        a, sd = r
        tp = a + q * sd
        cur = float(d["premium"].iloc[i - 1]) if i >= 1 else None
        if cur is not None and np.isfinite(cur):
            tp = max(tp, cur - gap)
        return tp
    return f


def _anchor_plus_qsigma(q: float, w: int) -> Callable:
    """目标溢价 = 近 w 日溢价中位数 + q×σ  —— 推荐口径。

    q<0 表示"比当前 regime 的常态便宜 |q| 个标准差", 而不是"比公平净值贵 3%"。
    这是把锚从【绝对净值】换成【自身近期分布】的核心改动。
    """
    def f(d: pd.DataFrame, i: int):
        r = regime_at(d, i, w)
        if r is None:
            return None
        a, sd = r
        return a + q * sd
    return f


def cand_rules() -> List[Rule]:
    rs = [
        Rule("fixed_3pct", "现状: fair×(1+3%)", _fixed(0.03)),
        Rule("fixed_6pct", "fair×(1+6%)", _fixed(0.06)),
        Rule("fixed_10pct", "fair×(1+10%)", _fixed(0.10)),
        Rule("fixed_12pct", "fair×(1+12%)", _fixed(0.12)),
    ]
    for w in (60, 120, 250):
        for q in (0.25, 0.4, 0.5):
            rs.append(Rule(f"pct{int(q*100)}_w{w}", f"近{w}日溢价 {int(q*100)}% 分位",
                           _roll_pct(q, w)))
    for w in (60, 120, 250):
        for dl in (0.005, 0.01, 0.02):
            rs.append(Rule(f"med_w{w}_-{int(dl*1000)}", f"近{w}日中位 −{dl*100:.1f}pp",
                           _roll_median_minus(dl, w)))
    for w in (60, 120):
        rs.append(Rule(f"mean-0.5sd_w{w}", f"近{w}日均值 −0.5σ", _roll_mean_minus_kstd(0.5, w)))
    rs.append(Rule("prev-1pp", "昨日溢价 −1pp", _prev_minus(0.01)))
    rs.append(Rule("prev-2pp", "昨日溢价 −2pp", _prev_minus(0.02)))
    # ★ 推荐口径族: 锚 = 近 w 日溢价【中位数】, 目标 = anchor + q×σ
    for w in (60, 120):
        for q in (0.0, -0.5, -1.0):
            rs.append(Rule(f"anchor{w}_q{q:+.1f}",
                           f"近{w}日中位 {q:+.1f}σ", _anchor_plus_qsigma(q, w)))
    # ★★ 带可成交带宽: 目标 = max(anchor + qσ, 当时溢价 − gap)
    for gp in (0.015, 0.025, 0.035):
        for q in (-0.5, -1.0, -1.5):
            rs.append(Rule(f"w60_q{q:+.1f}_gap{gp*1000:.0f}",
                           f"近60日中位 {q:+.1f}σ,带宽{gp*100:.1f}pp",
                           _anchor_qsigma_gapcap(q, 60, gp)))
    return rs


# ------------------------------------------------------------------ 回测
def backtest(d: pd.DataFrame, rule: Rule, horizon: int = 5) -> dict:
    """逐日算 target, 用后续 horizon 天的日线最低价判成交。"""
    n = len(d)
    low = d["low"].to_numpy(float)
    fair = d["fair"].to_numpy(float)
    prem = d["premium"].to_numpy(float)
    if n < 40:
        return {"ok": False, "reason": "样本不足"}

    if 'regimes' not in d.attrs:
        from common import load_config
        prepare_regimes(d, load_config())
    targets = (rule.fn.prepare(d) if hasattr(rule.fn, 'prepare') else
               [rule.fn(d, i) for i in range(n)])
    n_eval = 0
    n_fill_same = 0          # 当日即触及
    n_fill_h = 0             # horizon 日内触及
    paid_pct: List[float] = []      # 成交当日实际付出的溢价
    vs_decision: List[float] = []   # 成交价溢价 − 决策日市价溢价(<0 表示比当场买便宜)
    wait_days: List[int] = []
    unreal: List[float] = []        # 到期仍未成交时 该日市价溢价(用于说明"踏空了多贵")

    for i in range(MIN_SAMPLE, n - 1):
        tp = targets[i]
        if tp is None or not np.isfinite(tp):
            continue
        n_eval += 1
        limit = fair[i] * (1.0 + tp)
        j_end = min(n - 1, i + horizon)
        hit = None
        if low[i] <= limit:
            hit = i
        else:
            for j in range(i + 1, j_end + 1):
                if low[j] <= limit:
                    hit = j
                    break
        if hit is None:
            unreal.append(float(prem[j_end]))
            continue
        if hit == i:
            n_fill_same += 1
        else:
            n_fill_h += 1
        wait_days.append(int(hit - i))
        paid = float(limit / fair[hit] - 1.0)
        paid_pct.append(paid)
        # 与"决策日直接按市价买"对比 —— 限价单真正省下的溢价
        vs_decision.append(paid - float(prem[i]))

    if n_eval == 0:
        return {"ok": False, "reason": "无有效样本"}

    def mm(x):
        return None if not x else {"mean": round(float(np.mean(x)), 5),
                                   "median": round(float(np.median(x)), 5)}

    n_fill = n_fill_same + n_fill_h
    return {
        "ok": True, "n_eval": n_eval,
        "fill_same_day": round(n_fill_same / n_eval, 4),
        "fill_within": round(n_fill / n_eval, 4),
        "horizon": horizon,
        "paid_premium": mm(paid_pct),
        "saved_vs_decision": mm(vs_decision),
        "wait_days_median": int(np.median(wait_days)) if wait_days else None,
        "miss_premium_median": round(float(np.median(unreal)), 5) if unreal else None,
    }


def bench_market(d: pd.DataFrame, col: str = "premium") -> dict:
    """对照: 无条件按市价买入, 付出多少溢价。"""
    s = d[col].dropna()
    return {"n": int(len(s)), "mean": round(float(s.mean()), 5),
            "median": round(float(s.median()), 5),
            "p25": round(float(s.quantile(0.25)), 5),
            "p75": round(float(s.quantile(0.75)), 5)}


def combination_backtest(d, cfg):
    """收盘价作市价执行代理；前日溢价作决策输入，限价用当日 low 判成交。

    分母为实际生成的计划金额（熔断与未挂加仓不计入）；另报原始预算与暂停天数。
    旧/新共用日期、fair 和前日溢价，以成交金额而非成交天数比较。
    """
    from strategy.nasdaq_trend_state import trend_series
    if 'regimes' not in d.attrs:
        prepare_regimes(d, cfg)
    # 全部数据读取与指标计算在执行循环之外。
    trends = (d.attrs['trends'] if 'trends' in d.attrs else trend_series(cfg, d.date).to_numpy())
    if 'decision_regimes' not in d.attrs:
        from strategy.nasdaq_regime_batch import PremiumRegimeBatch
        batch = PremiumRegimeBatch(cfg)
        cur = [None] + d.premium.iloc[:-1].tolist()
        d.attrs['decision_regimes'] = _RegimeSnapshot(zip(d.date, batch.series(d.attrs['code'], d.date, premiums=cur)))
    regimes = [d.attrs['regimes'][60][day] for day in d.date]
    ic = cfg['nasdaq']['intraday']
    daily = cfg['nasdaq']['dca']['daily_amount']
    records = []
    for i in range(20, len(d)):
        r = d.iloc[i]
        cur = float(d.iloc[i-1].premium)
        rg = regimes[i]
        if rg is not None:
            # z 用原函数对当前决策溢价计算，不能用已舍入的 anchor/sigma 重算。
            rg = d.attrs['decision_regimes'][r.date]
        if not rg or rg['z'] is None:
            continue
        z, anchor, sigma = rg['z'], rg['anchor'], rg['sigma']
        paused = cur > ic.get('premium_cap', .20) or z >= 2.5
        base = 0 if paused else daily * ic.get('base_frac', .6)
        add = 0 if paused or z >= ic.get('z_add_threshold', 0) else daily * ic.get('add_frac', .4) * np.clip(-z/2, 0, 1)
        trend = trends[i] if add else 0.0
        gap = ic['gap_cap'] * (1 - ic.get('trend_chase', .8) * max(trend, 0))
        target = round(round(r.fair, 4) * (1 + round(max(anchor + ic['target_q'] * sigma, cur-gap), 4)), 4)
        bamt = int(base / r.close // 100) * 100 * r.close
        aamt = int(add / target // 100) * 100 * target
        old_target = r.fair * (1 + max(anchor + ic['target_q'] * sigma, cur-ic['gap_cap']))
        old_amt = int(daily / old_target // 100) * 100 * old_target
        records.append({'date': r.date, 'planned': bamt+aamt,
                        'filled': bamt + (aamt if r.low <= target else 0),
                        'old_planned': old_amt, 'old_filled': old_amt if r.low <= old_target else 0,
                        'paused': paused})
    def segment(rows):
        planned = sum(x['planned'] for x in rows)
        old = sum(x['old_planned'] for x in rows)
        filled = sum(x['filled'] for x in rows)
        return {'rule_family': 'base_market_add_limit', 'n': len(rows), 'planned_amount': float(planned), 'fillable_amount': float(filled),
                'amount_ratio': filled/planned if planned else None,
                'old_amount_ratio': sum(x['old_filled'] for x in rows)/old if old else None,
                'paused_days': sum(x['paused'] for x in rows),
                'nominal_budget': daily*len(rows), 'nominal_budget_ratio': float(filled / (daily*len(rows))) if rows else None, 'base_multiplier_assumption': 1.0}
    return {k: segment(records[-n:] if n else records) for k, n in [('last25',25), ('last130',130), ('full',0)]}


# ------------------------------------------------------------------ 主流程
def run(codes: List[str], horizon: int, json_out: Optional[str]) -> dict:
    out: Dict[str, dict] = {}
    started = time.perf_counter()
    rules = cand_rules()
    from common import load_config
    cfg = load_config()
    from strategy.nasdaq_regime_batch import PremiumRegimeBatch
    from strategy.nasdaq_trend_state import trend_series
    batch = PremiumRegimeBatch(cfg)
    frames = {code: build_frame(code) for code in codes}
    dates = sorted({day for d in frames.values() if not d.empty for day in d.date})
    trends = trend_series(cfg, dates)
    def checkpoint():
        if json_out:
            path = Path(json_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + '.tmp')
            tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
            tmp.replace(path)
    for code in codes:
        d = frames[code]
        if d.empty or len(d) < 60:
            out[code] = {"ok": False, "reason": "数据不足"}
            checkpoint()
            print(f"[{code}] 数据不足；已保存部分结果", flush=True)
            continue
        prepare_regimes(d, cfg, batch)
        d.attrs['trends'] = trends.reindex(d.date).to_numpy()
        cur = [None] + d.premium.iloc[:-1].tolist()
        d.attrs['decision_regimes'] = _RegimeSnapshot(zip(d.date, batch.series(code, d.date, premiums=cur)))
        # 三段并看: 当前 regime(近 130 交易日)才是最相关的 —— 规则要在"高溢价常态"下
        # 也能成交才有意义; 全历史段只是参照。
        segs = {"cur": d.tail(130).reset_index(drop=True),
                "recent": d[d["date"] >= RECENT_FROM].reset_index(drop=True),
                "full": d}
        entry: Dict[str, dict] = {}
        for sname, sd in segs.items():
            if len(sd) < 60:
                entry[sname] = {"ok": False, "reason": f"{sname} 样本不足({len(sd)})"}
                continue
            entry[sname] = {
                "span": [str(sd["date"].min().date()), str(sd["date"].max().date()),
                         int(len(sd))],
                "benchmark": bench_market(sd),
                "rules": {r.key: dict(backtest(sd, r, horizon), **_rule_meta(r))
                          for r in rules},
            }
        out[code] = {"ok": True, "segments": entry, "combination": combination_backtest(d, cfg)}

        checkpoint()
        print(f"[{code}] 完成（含 full）；累计 {time.perf_counter()-started:.3f} 秒，已保存结果", flush=True)

    _print_report(out, codes, horizon)
    if json_out:
        print(f"\n已写入 {json_out}")
    return out


def _rule_meta(r: Rule) -> dict:
    return {"label": r.label}


def _print_report(out: dict, codes: List[str], horizon: int) -> None:
    for code in codes:
        r = out.get(code) or {}
        if not r.get("ok"):
            print(f"\n[{code}] 跳过: {r.get('reason')}")
            continue
        for tag, v in r.get("combination", {}).items():
            print(f"组合口径 {tag}: 计划 {v['planned_amount']:.2f} / 可成交 {v['fillable_amount']:.2f} 元；新 {v['amount_ratio']:.2%} vs 旧 {v['old_amount_ratio']:.2%}；熔断 {v['paused_days']} 天")
        print(f"\n{'='*104}\n[{code}]  成交率审计 (限价单在 {horizon} 个交易日内被日线最低价触及即算成交)")
        for sname in ("cur", "recent", "full"):
            e = r["segments"].get(sname)
            if not e or not e.get("ok", True):
                continue
            sp = e["span"]
            bm = e["benchmark"]
            tag = {"cur": "★当前 regime(近130交易日)",
                   "recent": "2025 起", "full": "全历史"}[sname]
            print(f"\n-- {tag}  {sp[0]} → {sp[1]}  n={sp[2]}")
            print(f"   基准(无条件按市价买): 平均溢价 {bm['mean']*100:6.2f}%  "
                  f"中位 {bm['median']*100:6.2f}%  "
                  f"[{bm['p25']*100:.2f}%, {bm['p75']*100:.2f}%]")
            print(f"   {'口径':<26}{'当日成交':>9}{f'{horizon}日成交':>10}"
                  f"{'成交溢价(中位)':>15}{'比当场买省':>12}{'等待(中位)':>11}"
                  f"{'未成交时市价溢价':>17}")
            rows = sorted(e["rules"].items(),
                          key=lambda kv: -(kv[1].get("fill_within") or 0))
            for _k, v in rows:
                if not v.get("ok"):
                    continue
                pd_ = v.get("paid_premium") or {}
                sv = (v.get("saved_vs_decision") or {}).get("median")
                print(f"   {v['label']:<26}{v['fill_same_day']*100:8.1f}%"
                      f"{v['fill_within']*100:9.1f}%"
                      f"{(pd_.get('median') or 0)*100:14.2f}%"
                      f"{(sv or 0)*100:+11.2f}pp"
                      f"{str(v.get('wait_days_median')):>11}"
                      f"{(v.get('miss_premium_median') or 0)*100:16.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description="溢价入场定价口径审计")
    ap.add_argument("--codes", default="513110,159632,513100",
                    help="逗号分隔的 ETF 代码")
    ap.add_argument("--horizon", type=int, default=5, help="成交判定窗口(交易日)")
    ap.add_argument("--json", default="data/nasdaq/audit_premium_entry.json", help="把结果写到该 json 路径")
    a = ap.parse_args()
    codes = [c.strip().zfill(6) for c in a.codes.split(",") if c.strip()]
    run(codes, a.horizon, a.json or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
