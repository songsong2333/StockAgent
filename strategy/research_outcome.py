"""按原始研究假设核验相对收益。独立于交易模拟，未扣除交易成本。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _day(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("日期无效")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Shanghai").tz_localize(None)
    return stamp.normalize()


def _dates(frame):
    index = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="coerce"))
    if index.tz is not None:
        index = index.tz_convert("Asia/Shanghai").tz_localize(None)
    return index.normalize()


def _window(frame, code, dates):
    data = frame.set_index(_dates(frame))
    data = data.loc[data.index.isin(dates)]
    source = str(frame.attrs.get("source", "")).lower()
    if (frame.attrs.get("is_proxy") or "指数" in source or "index" in source
            or ("is_proxy" in data and not data.is_proxy.isin([False, 0]).all())):
        raise ValueError(f"{code} 不接受指数代理")
    if data.index.has_duplicates:
        raise ValueError(f"{code} 核验期内日期重复")
    missing = dates.difference(data.index)
    if len(missing):
        raise ValueError(f"{code} 缺少 {missing[0].date()} 行情，不能顺延核验窗口")
    data = data.reindex(dates)
    fields = ["open", "close"] + (["volume"] if "volume" in data else [])
    values = data[fields].apply(pd.to_numeric, errors="coerce").astype(float)
    valid = (np.isfinite(values) & (values > 0)).all(axis=1)
    if not valid.all():
        raise ValueError(f"{code} 在 {dates[~valid][0].date()} 停牌或行情无效")
    return values


def evaluate(hypothesis: dict, bars: dict, as_of: str) -> dict:
    """从北京时间记录日之后第一个交易日开盘算至第 N 日收盘。

    as_of 为已收盘日期。使用全池可见交易日期的并集识别单标的缺口，不用自然日
    代替交易日。超额为两段复权区间收益之差，持平时两个方向均不命中。
    """
    code = str(hypothesis.get("code") or "").strip()
    benchmark = str(hypothesis.get("benchmark", "510300") or "").strip()
    direction, horizon = hypothesis.get("direction"), hypothesis.get("horizon")
    if not isinstance(horizon, (int, np.integer)) or horizon not in (5, 20, 60):
        return {"status": "unavailable", "reason": "核验期必须为 5、20 或 60 个交易日"}
    horizon = int(horizon)
    elapsed = 0

    def result(status, reason, **extra):
        return dict(status=status, reason=reason, horizon=horizon, elapsed=elapsed,
                    remaining=horizon - elapsed, **extra)

    if not code or not benchmark or code.zfill(6) == benchmark.zfill(6):
        return result("unavailable", "标的和基准必须存在且不同")
    if direction not in ("outperform", "underperform"):
        return result("unavailable", "假设方向无效")
    for c in (code, benchmark):
        frame = bars.get(c)
        if frame is None or frame.empty or not {"date", "open", "close"} <= set(frame):
            return result("unavailable", f"{c} 缺少日线日期、开盘或收盘价")
        if frame.attrs.get("basis") not in {"qfq", "hfq", "total_return"}:
            return result("unavailable", f"{c} 缺少可靠复权口径")
    try:
        start_after = _day(hypothesis.get("created"))
        cutoff = _day(as_of)
    except (ValueError, TypeError, OverflowError):
        return result("unavailable", "记录日或截止日无效")
    if cutoff <= start_after:
        return result("pending", "尚未到记录日后的首个交易日")

    days = pd.DatetimeIndex([])
    for frame in bars.values():
        if frame is None or frame.empty or "date" not in frame or frame.attrs.get("is_proxy"):
            continue
        index = _dates(frame)
        visible = index[(index > start_after) & (index <= cutoff)]
        days = days.union(visible.unique())
    days = days.sort_values()[:horizon]
    elapsed = len(days)
    if not elapsed:
        return result("pending", "暂无记录日之后已收盘的交易日")
    try:
        asset = _window(bars[code], code, days)
        base = _window(bars[benchmark], benchmark, days)
    except ValueError as exc:
        return result("unavailable", str(exc))
    if elapsed < horizon:
        return result("pending", f"已观察 {elapsed}/{horizon} 个交易日")
    asset_return = float(asset.close.iloc[-1]) / float(asset.open.iloc[0]) - 1
    benchmark_return = float(base.close.iloc[-1]) / float(base.open.iloc[0]) - 1
    excess = asset_return - benchmark_return
    if not math.isfinite(excess):
        return result("unavailable", "区间收益计算异常")
    if math.isclose(excess, 0., abs_tol=1e-12):
        excess = 0.  # 消除等比例价格在二进制浮点除法中的舍入差
    hit = excess > 0 if direction == "outperform" else excess < 0
    return result("evaluated", "同窗复权收益已核验，未计交易成本",
                  start=str(days[0].date()), end=str(days[-1].date()),
                  asset_return=asset_return, benchmark_return=benchmark_return, excess=excess, hit=hit)
