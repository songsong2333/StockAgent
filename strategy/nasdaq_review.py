"""每日复盘 —— 回答一个具体问题: "今天给出的策略, 合理吗?"

【为什么要复盘, 而不是只看回测】
回测回答"这套规则在过去 20 年赚不赚钱"; 复盘回答"这套规则今天有没有说错话"。
两者不可互相替代: 回测无法发现"数据源今天断了导致信号其实是旧的",
也无法发现"某个因子已经连跌 10 天失效"。复盘是【迭代闭环的传感器】——
它产出的诊断结论, 是 nasdaq_agent 决定"要不要挖新因子"的唯一依据。

【复盘的三条纪律】
1. 只评"已经能验证的": T 日跑复盘时, T-1 的信号已能用 T 日实际走势检验; T 日的信号
   要到 T+1 才能检验。绝不把还没发生的结果写成"已验证"。
2. 归因到因子, 不只归因到总分: 说"今天偏空"没有用; 要说是期货领先拖的还是溢价拖的,
   否则下周换了个方向我们不知道为什么。
3. 记录"错得离谱"的样本: 单日错了不重要, 但连续同向错 + 因子 IC 衰减 = 结构性问题。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from common import setup_logger, ensure_dir, PROJECT_ROOT

log = setup_logger("strategy.nasdaq_review")


# ------------------------------------------------------------------ 路径
def _dir(cfg: dict, sub: str) -> Path:
    d = cfg.get("paths", {}).get("nasdaq_dir", "data/nasdaq")
    p = Path(d)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    return p / sub if cfg.get("_preview") else ensure_dir(p / sub)


def signal_path(cfg: dict, date_str: str) -> Path:
    return _dir(cfg, "signals") / f"{date_str}.json"


def save_signal(cfg: dict, payload: dict) -> Path:
    """落盘当日信号(供次日复盘检验)。"""
    date_str = payload.get("asof") or datetime.now().strftime("%Y-%m-%d")
    p = signal_path(cfg, date_str)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p


def recent_signals(cfg: dict, n: int = 30) -> List[dict]:
    d = _dir(cfg, "signals")
    files = sorted(d.glob("*.json"))[-n:]
    out = []
    for f in files:
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


# ------------------------------------------------------------------ 因子 IC
def tradable_returns(cfg: dict) -> pd.Series:
    """可交易口径的日收益: 候选池纳指 ETF 等权组合。

    IC 必须检验"因子能否预测我真正能买的东西"。用 NDX 的日期做前瞻收益是错的 ——
    A股与美股交易日不同, 直接 reindex 会把大部分样本变成 NaN, 剩下的也对不齐时点。
    """
    from collector.nasdaq_collector import load_etf_daily, pool_codes
    srs = []
    for code in pool_codes(cfg):
        d = load_etf_daily(cfg, code)
        if d.empty:
            continue
        d = d.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        s = d.set_index("date")["close"].astype(float)
        s = s[~s.index.duplicated(keep="last")]
        srs.append(s.pct_change())
    if not srs:
        return pd.Series(dtype=float)
    return pd.concat(srs, axis=1).mean(axis=1).dropna()


def factor_ic(cfg: dict, window: int = 60, horizons=(1, 5, 20),
              skip_gap: bool = True) -> pd.DataFrame:
    """各因子在多个前瞻周期上的 Rank-IC(与"可交易纳指ETF等权组合收益")。

    IC_h = spearman(factor_score_T, tradable_return_{T→T+h})     (skip_gap=False)
    IC_h = spearman(factor_score_T, tradable_return_{T+1→T+h+1}) (skip_gap=True, 默认)

    为什么必须多周期: 一个因子在 1 日上是反转、在 20 日上可能是动量 —— 两者都对,
    只是服务于不同钱包(定投看短周期节奏, 趋势看 20 日方向)。只报 1 日 IC 会得出
    "动量因子全都失效"的错误结论。本表一次给出 h=1/5/20。

    ⚠️【skip_gap 是这条链路最容易自我欺骗的地方, 默认必须为 True】
    决策时点 = A股 T 日【收盘之后】(15:00 收盘, 盘后生成信号)。所以 close(T) 是
    【不可能成交】的价格 —— 等你看到信号, 当天已经收市了。若未来收益从 close(T) 起算,
    就把 close(T)→close(T+1) 这段隔夜缺口算进了因子业绩, 而这段恰恰是"A股 ETF 次日
    补涨美股 T 日/ T-1 行情"的机械跳空(也正因如此, 几乎所有外盘类因子在 lag0 下都能
    刷出 +0.3 的假 IC, 见 timing_check)。
    故默认跳掉第 1 天: 从 close(T+1) 起算 —— 那一天你才真的买得进去。
    想复现"含缺口"口径做对照, 显式传 skip_gap=False。

    ⚠️ 显著性: 滚动窗口彼此重叠 → 有效样本远小于名义 N, 本表只作【方向参考】,
       不做显著性断言。ic_ir 用重叠窗口的均值/标准差近似, 天然偏乐观。
    """
    from strategy.nasdaq_factors import build_factor_panel, FACTORS
    panel = build_factor_panel(cfg, strict=True)
    if panel.empty:
        return pd.DataFrame()
    trad = tradable_returns(cfg)
    if trad.empty:
        return pd.DataFrame()
    names = [n for n in FACTORS if n in panel.columns]
    rows = []
    for h in horizons:
        shift = int(h) + (1 if skip_gap else 0)
        fwd = (1 + trad).rolling(int(h)).apply(np.prod, raw=True).shift(-shift) - 1
        for name in names:
            s = pd.to_numeric(panel[name], errors="coerce")
            df = pd.DataFrame({"f": s, "r": fwd.reindex(panel.index)}).dropna()
            df = df[df["f"].abs() > 1e-9]     # 因子分恒为常数(无历史)时不参与
            if len(df) < 30:
                rows.append({"factor": name, "horizon": h, "ic_all": None, "ic_mean": None,
                             "ic_ir": None, "ic_last": None, "n": int(len(df)), "hit": None})
                continue
            ic_series = []
            for i in range(window, len(df) + 1, max(1, window // 3)):
                sub = df.iloc[max(0, i - window):i]
                if len(sub) >= 20:
                    v = _spearman(sub["f"], sub["r"])
                    if v is not None and not np.isnan(v):
                        ic_series.append(v)
            ic_all = _spearman(df["f"], df["r"])
            hit = float((np.sign(df["f"]) == np.sign(df["r"])).mean())
            rows.append({
                "factor": name, "horizon": h,
                "ic_all": round(float(ic_all), 4) if ic_all is not None and not np.isnan(ic_all) else None,
                "ic_mean": round(float(np.mean(ic_series)), 4) if ic_series else None,
                "ic_ir": round(float(np.mean(ic_series) / np.std(ic_series)), 3)
                if ic_series and np.std(ic_series) > 0 else None,
                "ic_last": round(float(ic_series[-1]), 4) if ic_series else None,
                "n": int(len(df)),
                "hit": round(hit, 3),
            })
    return pd.DataFrame(rows)


def _spearman(a: pd.Series, b: pd.Series) -> Optional[float]:
    try:
        if a.nunique() < 3 or b.nunique() < 3:
            return None
        return float(a.rank().corr(b.rank()))
    except Exception:
        return None


def factor_health(cfg: dict, ic_window: int = 60) -> dict:
    """因子健康度。

    【判据分层 —— 这是本模块最重要的一条纪律】
    · 长期 IC(全样本)决定"这个因子到底有没有方向": 用于判定 失效 / 符号相反。
      —— 全样本 ic_all 在 12 年 3000+ 样本上算, 抗单段行情噪声。
    · 滚动 IC(近 ic_window 日)只用来发现"漂移": 近期方向与长期方向相反 → 标记 watch,
      触发 agent 去调查, 但【不直接改权重】。
    为什么必须分开: 早期版本只看滚动 IC, 得到 ndx_mom IC=-0.159"强烈反向"的结论;
    换成 12 年全样本后只有 -0.001。近 60 天的排名不能支撑一次翻符号 —— 那叫追噪声。
    """
    ns = cfg.get("nasdaq", {}).get("iterate", {}) or {}
    thr = float(ns.get("ic_decay_threshold", 0.03))
    ic = factor_ic(cfg, window=ic_window)
    if ic.empty:
        return {"ok": False, "error": "因子面板为空", "table": []}
    from strategy.nasdaq_factors import weights
    w = weights(cfg)

    rows = []
    for name in ic["factor"].unique():
        sub = ic[ic["factor"] == name]
        by_h = {int(r["horizon"]): r for _, r in sub.iterrows()}
        # 主判据取 h=20(趋势钱包关心的周期), 缺失则退到 h=5
        def _get(h, col):
            r = by_h.get(h)
            if r is None:
                return None
            v = r.get(col)
            return None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v)
        ic_long = _get(20, "ic_all")
        if ic_long is None:
            ic_long = _get(5, "ic_all")
        ic_roll = _get(20, "ic_mean")
        if ic_roll is None:
            ic_roll = _get(5, "ic_mean")
        n = int(by_h.get(20, by_h.get(5, {})).get("n") or 0)
        wt = w.get(name, 0.0)

        status, note = "正常", ""
        if n < 60 or ic_long is None:
            status = "样本不足"
            note = f"有效样本 {n} 天(需 ≥60); 该因子历史刚开始累积"
        elif abs(ic_long) < thr:
            status = "失效"
            note = f"长期|IC|={abs(ic_long):.3f} < {thr} → 无预测力"
        elif wt != 0 and np.sign(ic_long) != np.sign(wt):
            status = "符号相反"
            note = f"长期IC={ic_long:+.3f} 与配置权重方向相反 → 该翻符号(需样本外验证)"
        elif abs(ic_long) < thr * 2:
            status = "偏弱"
            note = f"长期|IC|={abs(ic_long):.3f} 仅略高于门槛 {thr}"
        drift = (ic_roll is not None and ic_long is not None
                 and np.sign(ic_roll) != np.sign(ic_long) and abs(ic_roll) >= thr)
        if drift and status == "正常":
            status, note = "近期漂移", f"近{ic_window}日IC={ic_roll:+.3f} 与长期{ic_long:+.3f} 反向 → 观察"
        elif drift:
            note += f"; 且近{ic_window}日IC={ic_roll:+.3f} 反向"

        rec = {"factor": name, "weight": wt, "status": status, "note": note, "n": n,
               "ic_long": ic_long, "ic_roll": ic_roll}
        for h in (1, 5, 20):
            rec[f"ic{h}"] = _get(h, "ic_all")
            rec[f"hit{h}"] = _get(h, "hit")
        rows.append(rec)
    rows.sort(key=lambda x: (x["status"] != "正常",
                             -(abs(x["ic_long"]) if x.get("ic_long") is not None else -1)))
    return {"ok": True, "ic_window": ic_window, "threshold": thr, "table": rows,
            "failing": [x["factor"] for x in rows if x["status"] in ("失效", "符号相反")],
            "watching": [x["factor"] for x in rows if x["status"] == "近期漂移"],
            "insufficient": [x["factor"] for x in rows if x["status"] == "样本不足"]}


# ------------------------------------------------------------------ 时序体检(未来函数探测)
def timing_check(cfg: dict) -> dict:
    """探测"未来函数"—— 本项目最贵的一类 bug, 单独体检一次。

    【为什么必须专门做这件事】
    本项目真实踩过: 曾把迷你纳指期货 NQ 的滞后设为 0(以为"24h 交易 = A股收盘时能看到
    当日 bar"), 结果"NQ 昨日涨幅"对未来 5 日 ETF 收益的 RankIC 高达 +0.297, 且前后半段
    一致(+0.304/+0.289), 看起来是本系统最强的因子。真相是: 期货日线 bar 与现货日线 bar
    是同一场美股交易(corr=+0.953), lag=0 等于偷看 T 日美股; 那 0.30 的 IC 全部来自
    "A股 ETF 次日补涨美股 T 日行情"这个机械缺口 —— 剔除 T→T+1 那一天后只剩 -0.036。

    检测原理: 对每条序列构造 `ret1`, 分别用 lag=0 与 lag=1 对齐, 再对【含缺口】的
    未来收益算 RankIC。若 |IC(lag0)| 远大于 |IC(lag1)|, 说明该序列在 lag0 下能被
    "次日机械补涨"喂出虚假 IC —— 即它绝不能用 lag0。
    这是回归测试: SERIES_LAG 一旦被人改回 0, 这里会立刻报警。
    """
    from collector.nasdaq_collector import load_series, SERIES
    from strategy.nasdaq_factors import SERIES_LAG, _align
    trad = tradable_returns(cfg)
    if trad.empty:
        return {"ok": False, "error": "无可交易收益序列", "rows": []}
    dates = trad.index
    fwd = (1 + trad).rolling(5).apply(np.prod, raw=True).shift(-5) - 1
    rows, leaking = [], []
    for sym in SERIES:
        # QQQ 历史有洞, 但时序检测只关心近段对齐, 无碍
        df = load_series(cfg, sym)
        if df.empty or len(df) < 400:
            continue
        ics = {}
        for lag in (0, 1):
            c = _align(df, dates, lag, "close")
            f = c.pct_change(1).replace([np.inf, -np.inf], np.nan)
            d = pd.DataFrame({"f": f, "r": fwd}).dropna()
            d = d[d["f"].abs() > 1e-12]
            ics[lag] = _spearman(d["f"], d["r"]) if len(d) >= 200 else None
        i0, i1 = ics.get(0), ics.get(1)
        used = SERIES_LAG.get(sym, 1)
        ratio = (abs(i0) / abs(i1)) if (i0 is not None and i1 is not None and abs(i1) > 1e-6) else None
        ok = not (i0 is not None and i1 is not None and abs(i0) > 3 * abs(i1) + 0.05 and used == 0)
        rows.append({"sym": sym, "ic_lag0": i0, "ic_lag1": i1, "used_lag": used,
                     "leak_ratio": round(ratio, 2) if ratio else None, "ok": ok})
        if not ok:
            leaking.append(sym)
    return {"ok": len(leaking) == 0, "leaking": leaking, "rows": rows,
            "note": "ic_lag0 明显大于 ic_lag1 = 该序列在 lag0 下存在未来函数, must use lag>=1"}


# ------------------------------------------------------------------ 结果检验
def evaluate_last_signal(cfg: dict) -> dict:
    """用 T 日实际走势检验 T-1 的信号。无 T-1 信号 → 明确说"无可检验样本"。"""
    from collector.nasdaq_collector import load_etf_daily, load_series
    sigs = recent_signals(cfg, n=5)
    if not sigs:
        return {"ok": False, "reason": "还没有历史信号可检验(今天可能是首次运行)"}
    prev = sigs[-1]
    asof = pd.Timestamp(prev.get("asof"))
    checks = []
    # 标的当日表现
    for t in prev.get("trend", []) or []:
        code = t.get("code")
        if not code:
            continue
        e = load_etf_daily(cfg, code)
        if e.empty:
            continue
        e = e.copy()
        e["date"] = pd.to_datetime(e["date"])
        after = e[e["date"] > asof]
        if after.empty:
            checks.append({"code": code, "action": t.get("action"), "ret_next": None,
                           "note": "次日数据未出(尚未到 T+1)"})
            continue
        r = float(after.iloc[0]["close"] / e[e["date"] <= asof].iloc[-1]["close"] - 1)
        checks.append({"code": code, "action": t.get("action"), "ret_next": round(r, 5),
                       "note": ""})
    # 指数口径(用于判断方向分是否有解释力)
    idx_ret = None
    ndx = load_series(cfg, "NDX")
    if not ndx.empty:
        n = ndx.copy()
        n["date"] = pd.to_datetime(n["date"])
        after = n[n["date"] > asof]
        if not after.empty:
            idx_ret = round(float(after.iloc[0]["close"] / n[n["date"] <= asof].iloc[-1]["close"] - 1), 5)
    sc = prev.get("snapshot", {}).get("score")
    verdict = "待定"
    if idx_ret is not None and sc is not None:
        same = np.sign(idx_ret) == np.sign(sc)
        verdict = "方向一致" if same else "方向不一致"
        if abs(sc) < 0.10:
            verdict = "中性(无有效方向判断)"
    return {"ok": True, "checked_signal_asof": prev.get("asof"),
            "signal_score": sc, "dca": (prev.get("dca") or {}).get("total_amount"),
            "index_next_ret": idx_ret, "verdict": verdict, "etf_checks": checks}


# ------------------------------------------------------------------ 盘中指令执行检验
def intraday_execution_check(cfg: dict, date: Optional[str] = None) -> dict:
    """检验"当天给出的挂单价, 到底能不能成交"。

    为什么这条属于复盘的核心而不是花边:
      盘中每半小时给的都是【限价单】(目标买入价 + 股数)。这类建议对错不看涨跌, 只看
      一件事 —— 价格有没有真的碰到。如果连续多日"目标价距当日最低价还差 3%", 那说明
      溢价预算定得太严, 系统在给一份永远执行不了的指令; 反过来若每次都远高于最低价,
      说明预算太松, 白付了溢价。这个偏差只有把"挂单价"与"当日实际价格区间"对照才能看见。

    数据来源: data/nasdaq/intraday/<date>.json(每次正式运行记录一条)。
    没有审计文件时返回 ok=False, 而不是猜一个结论。
    """
    from collector.nasdaq_collector import load_etf_daily
    date = date or datetime.now().strftime("%Y-%m-%d")
    p = _dir(cfg, "intraday") / f"{date}.json"
    if not p.exists():
        return {"ok": False, "reason": f"无 {date} 的盘中审计记录(intraday/{date}.json)"}
    try:
        recs = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "reason": f"审计文件不可解析: {e}"}
    if not isinstance(recs, list) or not recs:
        return {"ok": False, "reason": "审计记录为空"}

    # 当日实际价格区间: 优先用日线 OHLC, 缺失则退到盘中快照的极值
    def _range(code):
        try:
            d = load_etf_daily(cfg, code)
            if d is not None and not d.empty:
                d = d.copy()
                d["date"] = pd.to_datetime(d["date"])
                seg = d[d["date"].dt.strftime("%Y-%m-%d") == date]
                if not seg.empty:
                    return float(seg.iloc[-1].get("low", seg.iloc[-1]["close"])), \
                        float(seg.iloc[-1].get("high", seg.iloc[-1]["close"])), "daily"
        except Exception:
            pass
        try:
            from collector.nasdaq_realtime import load_realtime
            rt = load_realtime(cfg, day=date)
            rt = rt[rt["code"].astype(str).str.zfill(6) == code]
            if not rt.empty:
                return float(rt["price"].min()), float(rt["price"].max()), "intraday"
        except Exception:
            pass
        return None, None, None

    rows, notes = [], []
    buys = [r for r in recs if r.get("code") and r.get("target")]
    if buys:
        # 旧档沿用当时已送达的最后一条记录。新档仅按本地生成顺序复核。
        cur = next((r for r in reversed(buys) if r.get("pushed", True)), buys[-1])
        code = str(cur["code"]).zfill(6)
        low, high, src = _range(code)
        row = {"code": code, "name": cur.get("name"), "audit_count": len(recs),
               "target": cur["target"], "shares": cur.get("shares"),
               "day_low": low, "day_high": high, "range_src": src,
               "trend": cur.get("trend"), "base_shares": cur.get("base_shares"),
               "base_amount": cur.get("base_amount"), "add_shares": cur.get("add_shares"),
               "paused_reason": cur.get("paused_reason"),
               "paused_streak_days": cur.get("paused_streak_days")}
        if low and cur.get("target"):
            row["filled"] = bool(low <= cur["target"])
            # miss 口径: 现价还要【再跌多少】才碰到挂单价(正数=还差这么多, 0=刚好)
            row["miss_pct"] = round(low / cur["target"] - 1.0, 4)
        rows.append(row)
        if src == "intraday":
            notes.append("当日日线尚未落库, 价格区间取自盘中快照(覆盖不全, 仅供参考)")
    sells = []
    for r in recs:
        for s in r.get("sells") or []:
            code = str(s.get("code", "")).zfill(6)
            lo, hi, src = _range(code)
            for t in s.get("tranches") or []:
                if t.get("price") is None or hi is None or lo is None:
                    continue
                side = t.get("side") or "above"
                # 触发方向必须分开判: 止盈是"涨到"(最高价≥目标), 移动止损是"跌破"(最低价≤目标)。
                # 早期版本一律用"最高价≥目标"判定, 结果止损档恒为真 —— 全表看起来全在触发。
                if side == "below":
                    trig = bool(lo <= t["price"])
                elif side == "now":
                    trig = True          # 溢价减仓是即时单, 无价格条件
                else:
                    trig = bool(hi >= t["price"])
                sells.append({"code": code, "kind": t["kind"], "side": side,
                              "target": t["price"], "shares": t.get("shares"),
                              "day_low": lo, "day_high": hi, "triggered": trig})
    # 卖出档去重(同一天多次运行会重复出现), 保留是否触发过
    dedup = {}
    for s in sells:
        k = (s["code"], s["kind"], s["target"], s["side"])
        dedup[k] = dedup.get(k, False) or s["triggered"]
    sell_rows = [{"code": k[0], "kind": k[1], "target": k[2], "side": k[3], "triggered": v}
                 for k, v in dedup.items()]
    return {"ok": True, "date": date, "runs": len(recs), "buy": rows,
            "sell": sell_rows, "notes": notes}


# ------------------------------------------------------------------ 复盘报告
def build_review(cfg: dict, decision: Optional[dict] = None) -> dict:
    """产出一份完整复盘。decision 为当日 run() 结果(可省)。"""
    from collector.nasdaq_collector import data_quality
    from strategy.nasdaq_factors import latest_snapshot
    ns = cfg.get("nasdaq", {}).get("iterate", {}) or {}
    ic_win = int(ns.get("ic_window", 60))

    snap = (decision or {}).get("snapshot") or latest_snapshot(cfg, strict=False)
    dq = data_quality(cfg)
    health = factor_health(cfg, ic_window=ic_win)
    ev = evaluate_last_signal(cfg)
    tc = timing_check(cfg)
    iex = intraday_execution_check(cfg)

    issues: List[str] = []
    if not dq["ok"]:
        issues += [f"[数据] {x}" for x in dq["issues"]]
    if not tc.get("ok", True):
        for sym in tc.get("leaking", []):
            row = next((x for x in tc["rows"] if x["sym"] == sym), {})
            issues.append(f"[时序] {sym} 在 lag=0 下存在未来函数 "
                          f"(IC {row.get('ic_lag0')} vs lag1 {row.get('ic_lag1')}) "
                          f"→ 必须退回 lag>=1, 否则所有回测结论作废")
    if health.get("ok"):
        for f in health.get("failing", []):
            row = next((x for x in health["table"] if x["factor"] == f), {})
            issues.append(f"[因子] {f} {row.get('status')}: {row.get('note')}")
        for f in health.get("watching", []):
            row = next((x for x in health["table"] if x["factor"] == f), {})
            issues.append(f"[观察] {f} {row.get('note')}")
    if ev.get("ok") and ev.get("verdict") == "方向不一致":
        issues.append(f"[信号] {ev['checked_signal_asof']} 的方向分与次日纳指实际走势相反 "
                      f"(信号{ev.get('signal_score')} vs 实际{ev.get('index_next_ret')})")

    # 是否需要触发迭代 —— 分三类, 处理方式不同, 不可混为一谈
    #   数据类: 重采/修数据源即可, 不是模型问题
    #   因子类: 才是"策略变弱"的信号, 交给 nasdaq_agent 做诊断与挖掘
    #   观察类: 只是漂移, 记录不动作(避免追噪声)
    need_data_fix = bool([x for x in issues if x.startswith("[数据]")])
    need_iterate = bool([x for x in issues if x.startswith("[因子]")]) or \
        (ev.get("ok") and ev.get("verdict") == "方向不一致")
    need_watch = bool([x for x in issues if x.startswith("[观察]")])
    return {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "asof": snap.get("asof"),
        "score": snap.get("score"), "score_dca": snap.get("score_dca"),
        "data_quality": dq,
        "timing_check": tc,
        "intraday_check": iex,
        "factor_health": health,
        "evaluation": ev,
        "issues": issues,
        "need_data_fix": need_data_fix,
        "need_iterate": need_iterate,
        "need_watch": need_watch,
        "factors": snap.get("factors", {}),
        "weights": snap.get("weights", {}),
    }


def _fmt_pct(v, digits=2):
    try:
        return f"{float(v):+.{digits}%}"
    except Exception:
        return "-"


def render_review_md(rev: dict, decision: Optional[dict] = None) -> str:
    """生成 Markdown 复盘。"""
    L = [f"🔍 纳指策略复盘 | {rev['date']}",
         "━" * 20]

    # 1) 当日决策回放
    L.append("【一、当日决策回放】")
    if decision:
        dca = decision.get("dca", {})
        gate = decision.get("selection", {}).get("gate", {})
        L.append(f"· 因子综合分 {rev.get('score')} / 定投分 {rev.get('score_dca')}")
        if dca.get("paused"):
            L.append(f"· 定投: 暂停 — {dca.get('reason')}")
        else:
            L.append(f"· 定投: 合计 ¥{dca.get('total_amount')} "
                     f"(基准¥{dca.get('daily_amount_base')} × 倍率{dca.get('mult_base')})")
        if gate.get("all_blocked"):
            L.append(f"· ⚠️ 跟踪名单全部高溢价({_fmt_pct(gate.get('lowest_premium'))}起), 场内不建议买入")
        else:
            L.append(f"· 可买标的: {','.join(gate.get('buyable_codes', []))}")
    else:
        L.append("· (未提供当日决策对象, 仅输出体检结果)")

    # 2) 上次信号的事后检验
    L += ["", "【二、上次信号的事后检验】"]
    ev = rev.get("evaluation", {})
    if not ev.get("ok"):
        L.append(f"· {ev.get('reason')}")
    else:
        L.append(f"· 检验对象: {ev.get('checked_signal_asof')} 发出的信号 "
                 f"(方向分 {ev.get('signal_score')})")
        L.append(f"· 纳指次日实际 {_fmt_pct(ev.get('index_next_ret'))} → 结论: {ev.get('verdict')}")
        for c in ev.get("etf_checks", [])[:4]:
            if c.get("ret_next") is None:
                L.append(f"   - {c['code']} 策略:{c['action']} — {c['note']}")
            else:
                L.append(f"   - {c['code']} 策略:{c['action']} → 次日 {_fmt_pct(c['ret_next'])}")

    # 3) 因子健康度
    L += ["", f"【三、因子健康度(滚动IC, 窗口{rev.get('factor_health', {}).get('ic_window')}日)】"]
    fh = rev.get("factor_health", {})
    if not fh.get("ok"):
        L.append(f"· {fh.get('error')}")
    else:
        L.append("因子 | 权重 | IC(1d) | IC(5d) | IC(20d) | 近期漂移 | 状态")
        for r in fh["table"]:
            def _s(v):
                return "-" if v is None or pd.isna(v) else f"{v:+.3f}"
            drift = _s(r.get("ic_roll"))
            if r.get("ic_long") is not None and r.get("ic_roll") is not None \
                    and np.sign(r["ic_long"]) == np.sign(r["ic_roll"]):
                drift = "—"
            L.append(f"· {r['factor']} | {r['weight']:+.2f} | {_s(r.get('ic1'))} | "
                     f"{_s(r.get('ic5'))} | {_s(r.get('ic20'))} | {drift} | {r['status']}")
        L.append("  注: IC = 因子分与「可交易纳指ETF等权组合」未来收益的秩相关(全样本)。")
        L.append("       收益自【T+1 收盘】起算, 跳过 close(T)→close(T+1) —— 决策在 T 日收盘后做出,")
        L.append("       close(T) 已不可能成交; 不跳过就等于把次日隔夜机械跳空算成因子业绩。")
        L.append("       状态由【长期 IC】决定方向; 近 60 日 IC 只用于发现漂移, 不直接改权重")
        L.append("       —— 短期排名不足以支撑翻符号。|IC|<0.03 视为无预测力。")

    # 4) 数据体检
    L += ["", "【四、数据体检】"]
    dq = rev.get("data_quality", {})
    if dq.get("ok") and not dq.get("notes"):
        L.append("· 必需序列全部完整且新鲜 ✓")
    else:
        if dq.get("ok"):
            L.append("· 必需序列全部完整且新鲜 ✓")
        for x in dq.get("issues", []):
            L.append(f"· ⚠️ 必需 {x}")
        for x in dq.get("notes", []):
            L.append(f"· ℹ️ 参考 {x}")

    # 4b) 时序体检(未来函数探测)
    tc = rev.get("timing_check", {})
    if tc.get("rows"):
        L += ["", f"【四b、时序体检(未来函数探测)】{'✓ 无泄漏' if tc.get('ok') else '⚠️ 发现泄漏'}"]
        L.append("序列 | IC(lag0) | IC(lag1) | 实际用 | 泄漏倍数")
        for r in tc["rows"]:
            f = lambda v: "  n/a" if v is None else f"{v:+.3f}"
            L.append(f"· {r['sym']} | {f(r['ic_lag0'])} | {f(r['ic_lag1'])} | lag{r['used_lag']} | "
                     f"{r['leak_ratio'] if r['leak_ratio'] is not None else '-'}"
                     + ("" if r["ok"] else "  ⚠️"))
        L.append("  注: IC(lag0) 远大于 IC(lag1) 说明该序列在 lag0 下被「A股次日机械补涨美股」")
        L.append("      喂出虚假 IC。实测 NQ+NDX 均为 +0.30(lag0) → -0.03(lag1), 故全部锁定 lag1。")

    # 4c) 盘中指令执行检验
    iex = rev.get("intraday_check") or {}
    if iex.get("ok"):
        L += ["", f"【四c、盘中指令执行检验】{iex.get('date')} 共 {iex.get('runs')} 次运行"]
        for b in iex.get("buy") or []:
            if b.get("day_low") is None:
                L.append(f"· {b['code']} 挂单 {b['target']} × {b.get('shares')} 股 "
                         f"— 当日价格区间不可得, 无法判定")
                continue
            mark = ("✅ 可成交" if b.get("filled")
                    else f"❌ 未触及(还差 {_fmt_pct(b.get('miss_pct'))})")
            L.append(f"· {b['code']} 挂单 {b['target']} × {b.get('shares')} 股 | 当日区间 "
                     f"{b['day_low']}~{b['day_high']} → {mark}")
        for s in iex.get("sell") or []:
            arrow = "跌破" if s.get("side") == "below" else (
                "即时" if s.get("side") == "now" else "涨到")
            L.append(f"· 卖出 {s['code']} {s['kind']} @ {s['target']}（{arrow}）→ "
                     f"{'✅ 已触发' if s['triggered'] else '未触发'}")
        if iex.get("notes"):
            for n in iex["notes"]:
                L.append(f"  ⚠️ {n}")
        L.append("  注: 限价单的对错不看涨跌, 只看价格有没有碰到。若长期「未触及」, 说明溢价预算过严;")
        L.append("      若挂单价每次都远高于当日最低, 说明白付了溢价。这个偏差只能靠这张表看见。")
    elif iex.get("reason"):
        L += ["", f"【四c、盘中指令执行检验】{iex['reason']}"]

    # 5) 结论
    L += ["", "【五、结论】"]
    if rev.get("issues"):
        for x in rev["issues"]:
            L.append(f"· {x}")
        if rev.get("need_data_fix"):
            L.append("· → 数据类问题: 下一次采集脚本会自动重试; 若持续失败需检查数据源。")
        if rev.get("need_iterate"):
            L.append("· → 因子类问题: 已标记待迭代(见 nasdaq_agent), 需挖掘或调整因子。")
    else:
        L.append("· 无异常: 信号方向可解释、因子未失效、数据新鲜。策略维持。")
    insuff = rev.get("factor_health", {}).get("insufficient") or []
    if insuff:
        L.append(f"· 样本不足(暂不评判, 继续累积): {', '.join(insuff)}")
    L.append("")
    L.append("⚠️ 复盘评价的是「规则是否被合理执行」, 不是「今天赚没赚钱」。单日盈亏是噪声; "
             "连续同向错 + 因子IC衰减才是需要动手的信号。非投资建议。")
    return "\n".join(L)


def run(cfg: dict, decision: Optional[dict] = None, save: bool = True) -> dict:
    """跑一轮复盘, 落盘 md + json。"""
    rev = build_review(cfg, decision)
    md = render_review_md(rev, decision)
    if save:
        d = _dir(cfg, "review")
        (d / f"{rev['date']}.md").write_text(md, encoding="utf-8")
        (d / f"{rev['date']}.json").write_text(
            json.dumps(rev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        latest = _dir(cfg, "review").parent / "review_latest.md"
        latest.write_text(md, encoding="utf-8")
    log.info(f"复盘完成: issues={len(rev.get('issues', []))} need_iterate={rev.get('need_iterate')}")
    return {"review": rev, "markdown": md}


if __name__ == "__main__":
    from common import load_config
    cfg = load_config()
    out = run(cfg)
    print(out["markdown"])
