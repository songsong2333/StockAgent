#!/usr/bin/env python3
"""QDII 净值 ↔ 标的指数 的时点口径审计（可复跑）。

【这个脚本解决什么问题】
"净值日 D 的净值，反映哪一场美股收盘?" —— 决定 *估算 IOPV 的公式*，
而公式决定**每一笔买入价**。这里翻过三次车，每次都值得记下来：

  ① est_premium(T) = px(T)/nav(T) - 1
     → 未来函数: QDII 净值在 A股 T 日收盘时还没公布。

  ② 用"净值标签 D 对同一天美股"去测，得到 corr ≈ +0.05（≈0），
     于是误判"同口径假设是错的"，改成了"nav(D) 反映美股 D-1"。
     → 错在用**一个数据源的日期标签**去否定另一个数据源。

  ③ 真相（本脚本检验0 实测）: 天天基金 pingzhongdata 的日期标签
     **比真实估值日早一天**。证据两条，互相独立且互不依赖:
       · 官方净值日期(东财) 2026-09-30 的 2.0409
         恰好落在天天基金标签 2026-09-29 那一行 → 7/7 只标的全部逐值吻合
       · 该序列周末行占 19.2% ≈ 1/5 —— 真实估值日只在工作日,
         标签整体 -1 天正好把周一~周五映射成周日~周四, 周末占 1/5

【修正标签后的结论（可复跑复核）】
  nav(真实估值日 V) 反映的正是【同日 V 的纳指收盘】。
  · 修正标签后, 同日 corr ≈ +0.61（清洗后, n≈2400）
  · 未修正时, 最高相关出现在"标签 D+1"那一档 —— 那不是领先, 是标签偏移。

【教训（写进技能的那一条）】
  两个数据源的日期标签可能整体差一天。**不要用 A 的标签去否定 B，
  要用第三个权威源做锚**（这里 = 基金公司/东财公布的"净值日期"字段 +
  逐值比对，而不是比相关性）。相关性只能告诉你"哪一档最大",
  不能告诉你"那一档在真实日历上是哪一天"。

【两个检验，各自的陷阱】
  检验0 标签偏移  —— 必须最先做。用官方净值日期逐值比对，得到偏移天数。
  检验1 相关法    —— 定"哪一场"。陷阱: 净值序列含 19% 周末行, 不去掉会把
                     corr 从 0.61 稀释到 0.46; 且【绝不能用累计收益/水平值】
                     算相关 —— 两条都单调上行, 会得到 0.86+ 的完美假象。
  检验2 估计器误差 —— 挑公式。陷阱: 只看【中位数偏差】分辨不出候选
                     (误差是两个日收益之差, 中位天然≈0), 必须看 MAE/RMSE,
                     而且**只能比较"无未来函数"的候选**。

用法:
  .venv/bin/python scripts/audit_nav_alignment.py
  .venv/bin/python scripts/audit_nav_alignment.py --codes 513100 --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import load_config                                   # noqa: E402
from collector.nasdaq_collector import (                         # noqa: E402
    fetch_nav_history, load_etf_daily, load_series, pool_codes,
    asof_align, detect_nav_label_offset, nav_true_dates,
)

CACHE = ROOT / "data" / "nasdaq" / "nav_cache"
NAV_BASIS = ROOT / "data" / "nasdaq" / "nav_basis.json"


# ------------------------------------------------------------------ 数据
def raw_nav(code: str, refresh: bool = False) -> pd.Series:
    """原始净值历史（保留原始标签，供检验0 使用）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"nav_{code}.parquet"
    if p.exists() and not refresh:
        df = pd.read_parquet(p)
        return pd.Series(df["nav"].values, index=pd.DatetimeIndex(df["date"])).sort_index()
    s = fetch_nav_history(code)
    if not s.empty:
        pd.DataFrame({"date": s.index, "nav": s.values}).to_parquet(p, index=False)
    return s


def clean_nav(nav: pd.Series) -> tuple[pd.Series, dict]:
    """去周末行 + 去与前值完全相同的行（平值行会灌入零收益, 稀释相关）。"""
    if nav.empty:
        return nav, {"raw": 0}
    wd = nav.index.dayofweek
    n_weekend = int((wd >= 5).sum())
    w = nav[wd < 5]
    n_flat = int((w.diff().abs() < 1e-12).sum())
    return w[w.diff().abs().fillna(1) > 1e-12], {
        "raw": int(len(nav)), "weekend_dropped": n_weekend,
        "flat_dropped": n_flat, "clean": int(len(w) - n_flat)}


def us_index(cfg, sym: str = "NDX") -> pd.Series:
    d = load_series(cfg, sym)
    if d is None or d.empty:
        raise SystemExit(f"{sym} 序列缺失，先跑 update_all")
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").drop_duplicates("date", keep="last")
    return pd.Series(d["close"].values, index=pd.DatetimeIndex(d["date"])).sort_index()


def official_basis() -> dict:
    if not NAV_BASIS.exists():
        return {}
    return (json.loads(NAV_BASIS.read_text()) or {}).get("basis", {})


# ------------------------------------------------------------------ 检验0
def test0_label_offset(raw: pd.Series, official: dict) -> dict:
    """用官方"净值日期 + 净值"逐值比对, 定出标签偏移天数。

    做法: 官方给出 (nav_date, nav_value)。在原始序列里找哪一天的值 == nav_value,
    标签与该 nav_date 的差就是偏移 (真估值日 = 标签 - offset)。
    这比"比相关性"强得多: 它是逐值恒等匹配, 不依赖两个市场的日历对齐。
    """
    if not official or raw.empty:
        return {"ok": False, "reason": "无官方基准(nav_basis.json)或净值序列为空"}
    d0 = pd.Timestamp(official["nav_date"])
    v0 = float(official["nav"])
    offset = detect_nav_label_offset(raw, d0, v0)
    if offset is None:
        return {"ok": False, "reason": f"未找到净值 {v0} 的匹配行"}
    lab = d0 - pd.Timedelta(days=int(offset))
    return {"ok": True, "official_date": str(d0.date()), "official_nav": v0,
            "matched_label": str(lab.date()), "offset_days": int(offset),
            "offset_meaning": f"真估值日 = 标签 + {offset} 天"}


# ------------------------------------------------------------------ 检验1
def test1_alignment(nav: pd.Series, ndx: pd.Series, lags=(-1, 0, 1, 2)) -> dict:
    """nav 日收益 vs 「美股场次 ≤ 真估值日 − lag」的收益。

    在【修正标签后】的坐标系里跑:
      lag= 0 → 同日那一场（预期最佳, 即 nav(V) 反映美股 V）
      lag=+1 → 早一场（北京时间 V 日 15:00 能看到的"最近已收盘场次"）
      lag=-1 → 晚一场（未来场次; 若它反而最大, 说明标签还没修正干净）
    """
    nr = nav.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    xr = ndx.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    out = {}
    for lag in lags:
        v = asof_align(nr.index, xr, lag=lag, tol_days=8)
        d = pd.DataFrame({"nav": nr.values, "v": v.values}).dropna()
        c = d["nav"].corr(d["v"]) if len(d) > 30 else np.nan
        out[int(lag)] = {"n": int(len(d)), "corr": None if pd.isna(c) else round(float(c), 4)}
    best = max(out, key=lambda k: (out[k]["corr"] if out[k]["corr"] is not None else -9))
    return {"by_lag": out, "best_lag": int(best), "best_corr": out[best]["corr"]}


def robustness_check(nav_true: pd.Series, ndx: pd.Series,
                     offset_days: int, raw: pd.Series) -> dict:
    """口径敏感度矩阵: 同一个问题, 换一下口径就能算出差别很大的数字。

    这是本项目最容易骗到自己的地方 —— "相关性 0.46 / 0.61 / 0.86 到底哪个对?"
    答案是: 必须把【口径】和【数字】一起报, 单报数字没有意义。
    四个格子:
      甲 标签已修正 + 已清洗   → 应为本脚本的结论口径
      乙 标签已修正 + 未清洗   → 周末平值行稀释相关
      丙 标签未修正 + 已清洗   → 最高峰会跑到"次日"那一档(看起来像领先, 实为标签偏移)
      丁 标签未修正 + 未清洗   → 最常见也最糟的默认做法
    """
    grid = {}
    variants = {
        "甲_修正+清洗": nav_true,
        "乙_修正+未清洗": nav_true_dates(raw, offset_days),
        "丙_未修正+清洗": clean_nav(raw)[0],
        "丁_未修正+未清洗": raw,
    }
    for name, s in variants.items():
        if s.empty:
            continue
        t = test1_alignment(s, ndx, lags=(-1, 0, 1))
        corr_same = t["by_lag"][0]["corr"]
        best_lag = t["best_lag"]
        grid[name] = {"corr_at_same_day": corr_same,
                      "corr_at_best_lag": t["best_corr"],
                      "best_lag": best_lag,
                      "n": t["by_lag"][0]["n"]}
    return {
        "grid": grid,
        "reading": ("只看 corr_at_best_lag 会被骗: 丙/丁 会给出看起来更高或差不多的数字, "
                    "但它们的峰在 lag!=0(即'次日'), 那是标签偏移不是领先。"
                    "判定必须同时看 corr_at_same_day 是否显著为正"),
    }


def test2_estimator(nav: pd.Series, ndx: pd.Series, px: pd.Series) -> dict:
    """候选估计器 vs 真相。nav 索引须已修正为真估值日。单位 pp。

    【真相怎么定】A股 T 日 15:00 时, 基金篮子按"最近已收盘的美股 session"估值。
    北京 T 日 05:00 收盘的那一场 = 美股场次 T-1。所以
        真相 truth(T) = px(T)/nav(V=T-1) - 1
    —— 这个值当时【拿不到】(净值 T+1/T+2 才公布), 但事后可算, 所以能当标尺。

    【候选】
      A_stale1_no_tilt   px(T)/nav(V=T-2) - 1                  → 差的正是 r(T-1), 必然有偏
      B_reconstruct      px(T)/[nav(V=T-2)*(1+r_us(T-1))] - 1  ← 生产口径(合法重建)
      C_stale2_tilt      px(T)/[nav(V=T-3)*(1+r_us(T-1))] - 1
      X_lookahead        px(T)/nav(V=T)   - 1                  → 当时不可得, 仅供对照

    B 的 MAE 就是"nav×(1+指数收益)"重建下一个净值的误差 —— 这条才能说明
    生产公式靠不靠得住, 而不是拿一个本身就非法的数去比。
    """
    xr = ndx.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    a = px.index
    cols = {"px": px.reindex(a)}
    for k in (0, 1, 2, 3):
        cols[f"nav_m{k}"] = asof_align(a, nav, lag=k, tol_days=8)          # 真估值日 <= T-k
    cols["r1"] = asof_align(a, xr, lag=1, tol_days=8)                        # 美股场次 <= T-1
    d = pd.DataFrame(cols).dropna()
    need = ["nav_m0", "nav_m1", "nav_m2", "nav_m3", "r1"]
    d = d[(d["px"] > 0) & (d[need] > -0.99).all(axis=1)]
    d = d[(d["nav_m0"] > 0) & (d["nav_m1"] > 0) & (d["nav_m2"] > 0) & (d["nav_m3"] > 0)]
    if len(d) < 60:
        return {"n": int(len(d)), "note": "对齐后样本不足"}

    truth = d["px"] / d["nav_m1"] - 1.0
    cand = {
        "A_stale1_no_tilt": d["px"] / d["nav_m2"] - 1.0,
        "B_reconstruct(生产口径)": d["px"] / (d["nav_m2"] * (1.0 + d["r1"])) - 1.0,
        "C_stale2_tilt": d["px"] / (d["nav_m3"] * (1.0 + d["r1"])) - 1.0,
        "OLD_旧口径(nav标签T-1)": d["px"] / (d["nav_m0"] * (1.0 + d["r1"])) - 1.0,
        "X_lookahead(对照,当时不可得)": d["px"] / d["nav_m0"] - 1.0,
    }
    res = {}
    for name, e in cand.items():
        err = (e - truth).replace([np.inf, -np.inf], np.nan).dropna()
        err = err[err.abs() < 0.5]
        if err.empty:
            continue
        res[name] = {"n": int(len(err)),
                     "median_bias_pp": round(float(err.median()) * 100, 4),
                     "MAE_pp": round(float(err.abs().mean()) * 100, 4),
                     "RMSE_pp": round(float(np.sqrt((err ** 2).mean())) * 100, 4)}
    res["_truth_median_premium_pp"] = round(float(truth.median()) * 100, 4)
    res["_span"] = [str(d.index.min().date()), str(d.index.max().date()), int(len(d))]
    return res


# ------------------------------------------------------------------ 主流程
def audit_code(cfg, code: str, ndx: pd.Series, refresh: bool) -> dict:
    raw = raw_nav(code, refresh=refresh)
    if raw.empty or len(raw) < 120:
        return {"ok": False, "reason": "净值历史不足或接口失败"}
    off = test0_label_offset(raw, official_basis().get(code))
    if not off["ok"]:
        return {"ok": False, "reason": f"标签偏移未能确定: {off['reason']}"}
    nav, cs = clean_nav(raw)
    nav_true = nav_true_dates(nav, off["offset_days"])

    etf = load_etf_daily(cfg, code)
    if etf is None or etf.empty:
        return {"ok": False, "reason": "ETF 日线缺失"}
    e = etf.copy()
    e["date"] = pd.to_datetime(e["date"])
    e = e.sort_values("date").drop_duplicates("date", keep="last")
    px = pd.Series(e["close"].values, index=pd.DatetimeIndex(e["date"])).sort_index()

    return {"ok": True, "offset": off, "clean": cs,
            "span_true": [str(nav_true.index.min().date()), str(nav_true.index.max().date())],
            "test1": test1_alignment(nav_true, ndx),
            "robustness": robustness_check(nav_true, ndx, off["offset_days"], raw),
            "test2": test2_estimator(nav_true, ndx, px)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cfg = load_config()
    codes = ([c.strip().zfill(6) for c in args.codes.split(",")] if args.codes
             else [str(c).zfill(6) for c in pool_codes(cfg)])
    ndx = us_index(cfg, "NDX")
    print(f"NDX {len(ndx)} 点  {ndx.index.min().date()} → {ndx.index.max().date()}")

    report = {"ndx_points": int(len(ndx)), "codes": {}}
    for code in codes:
        r = audit_code(cfg, code, ndx, args.refresh)
        report["codes"][code] = r
        print(f"\n[{code}]", end=" ")
        if not r["ok"]:
            print("跳过:", r["reason"])
            continue
        o, cs = r["offset"], r["clean"]
        print(f"标签偏移={o['offset_days']:+d} 天 ({o['matched_label']} ↔ 官方 {o['official_date']}"
              f"={o['official_nav']})")
        print(f"  净值清洗 {cs['raw']} → {cs['clean']} 行 "
              f"(去周末 {cs['weekend_dropped']}, 去平值 {cs['flat_dropped']})  {r['span_true'][0]}→{r['span_true'][1]}")
        t1 = r["test1"]
        print("  检验1 修正标签后 (nav_ret_V vs 美股场次 ≤ 真估值日 − lag):")
        for lag, v in t1["by_lag"].items():
            c = v["corr"]
            print(f"     lag={lag:+d}  n={v['n']:5d}  corr={'  n/a' if c is None else f'{c:+.4f}'}"
                  f"{'   ←最佳' if lag == t1['best_lag'] else ''}")
        rb = r.get("robustness")
        if rb:
            print("  口径敏感度矩阵 (同一问题, 换口径能算出不同数字):")
            for name, g in rb["grid"].items():
                print(f"     {name:16s} 同日corr={g['corr_at_same_day']:+.4f}  "
                      f"最佳lag={g['best_lag']:+d} corr={g['corr_at_best_lag']:+.4f}  n={g['n']}")
        t2 = r["test2"]
        if "note" in t2:
            print(f"  检验2 跳过: {t2['note']}")
        else:
            print("  检验2 估计器误差 (vs 真相 px/nav_V=T, 单位 pp):")
            for name, v in t2.items():
                if name.startswith("_"):
                    continue
                print(f"     {name:26s} n={v['n']:5d} 中位偏差 {v['median_bias_pp']:+7.3f} "
                      f"MAE {v['MAE_pp']:6.3f} RMSE {v['RMSE_pp']:6.3f}")
            if "_truth_median_premium_pp" in t2:
                print(f"     (真相中位溢价 {t2['_truth_median_premium_pp']:.3f}pp; "
                      f"样本 {t2['_span'][0]}→{t2['_span'][1]} n={t2['_span'][2]})")

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\n已写出 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
