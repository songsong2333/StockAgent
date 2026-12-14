"""持仓页的单股趋势、支撑阻力和止损价位。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import resolve_data_path, to_qlib_code


def load_stock(qlib_code: str, cfg: dict) -> pd.DataFrame:
    p = resolve_data_path(cfg["paths"]["raw_dir"]) / f"{qlib_code}.parquet"
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def swing_levels(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 lookback: int = 30, band: float = 0.25, cluster_pct: float = 0.015) -> dict:
    """找近期支撑/阻力: 近 lookback 日的盘中高/低点, 距现价 ±band 内, 相近价位合并(cluster_pct内合一)。

    返回:
      resistance: 升序(最近阻力在前); resistance_touches: 各阻力触及次数(越大越关键)
      support: 降序(最近支撑在前)
    """
    h = high[-lookback:]; l = low[-lookback:]; c = float(close[-1])
    lo_bound, hi_bound = c * (1 - band), c * (1 + band)
    r_raw = sorted(round(float(x), 2) for x in h.tolist() if c < x <= hi_bound)
    s_raw = sorted(round(float(x), 2) for x in l.tolist() if lo_bound <= x < c)

    def cluster(levels):
        """合并相差 ≤cluster_pct 的相邻价位为一簇, 返回 [(价位均值, 触及次数)]。"""
        if not levels:
            return []
        groups = [[levels[0]]]
        for x in levels[1:]:
            if x <= groups[-1][-1] * (1 + cluster_pct):
                groups[-1].append(x)
            else:
                groups.append([x])
        return [(round(sum(g) / len(g), 2), len(g)) for g in groups]

    res = cluster(r_raw)                 # 升序: 最低阻力(最近)在前
    sup = list(reversed(cluster(s_raw)))  # 降序: 最高支撑(最近)在前
    return {
        "resistance": [p for p, _ in res[:3]],
        "resistance_touches": [t for _, t in res[:3]],
        "support": [p for p, _ in sup[:3]],
    }


def price_levels(code: str, cfg: dict, *, live_px: float = None) -> dict:
    """提供实时价时用它更新最后一根日线，供持仓页计算趋势和价位。"""
    df = load_stock(to_qlib_code(code), cfg)
    close = df["close"].to_numpy(float).copy()
    high = df["high"].to_numpy(float).copy()
    low = df["low"].to_numpy(float).copy()
    # 用实时价覆盖最后一根 → 所有后续计算以实时现价为基准, 压力位必在现价之上
    if live_px:
        lp = float(live_px)
        close[-1] = lp
        high[-1] = max(high[-1], lp)
        low[-1] = min(low[-1], lp)
    last_close = float(close[-1])

    def ma(n):
        return float(np.mean(close[-n:])) if len(close) >= n else np.nan
    ma5, ma10, ma20, ma60 = ma(5), ma(10), ma(20), ma(60)

    tr = np.maximum.reduce([
        high[-15:-1] - low[-15:-1],
        np.abs(high[-15:-1] - close[-16:-2]),
        np.abs(low[-15:-1] - close[-16:-2]),
    ])
    atr = float(np.mean(tr))

    pos_high = last_close / float(np.max(close[-250:])) - 1
    m5 = close[-1] / close[-6] - 1 if len(close) > 6 else np.nan
    lv = swing_levels(high, low, close)
    # 兜底: 压力位必在现价之上, 支撑位必在现价之下(突破无近端高点时给百分比位)
    if not lv["resistance"]:
        lv["resistance"] = [round(last_close * 1.05, 2), round(last_close * 1.12, 2)]
        lv["resistance_touches"] = [0, 0]
    if not lv["support"]:
        lv["support"] = [round(last_close * 0.95, 2)]
    extended = (last_close > ma20 * 1.10) or (m5 > 0.12)
    if extended:
        trend = f"短线急涨偏离 (5日{m5:+.0%}, 高于MA20 {(last_close/ma20-1):+.0%})"
    elif ma5 > ma10 > ma20 > ma60:
        trend = "多头排列"
    elif ma5 < ma10 < ma20 < ma60:
        trend = "空头排列"
    else:
        trend = "震荡/纠缠"

    if extended:
        entry_low = min(ma10, ma20) * 0.99
        entry_high = max(ma10, ma20) * 1.01
    else:
        entry_low = min(lv["support"][0], ma20) * 0.995
        entry_high = last_close * 1.01

    return {
        **lv, "last_close": last_close, "pos_high": pos_high, "trend": trend,
        "entry_low": entry_low, "entry_high": entry_high, "stop": entry_low - 1.5 * atr,
    }
