"""右侧波段。每行给出该交易日收盘后的目标，成交和成本由组合层处理。

调用方提供真实标的日线和包含预热期的交易日历。不能从价格数值判断数据
来源，已知指数代理须标记 DataFrame.attrs["is_proxy"] = True 或提前剔除。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.entry_exit import atr, efficiency_ratio


def _quotes(frame: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """不前填缺失行情。重复、无成交或价格矛盾的交易日视为缺失。"""
    fields = ["open", "high", "low", "close"]
    if frame.empty or frame.attrs.get("is_proxy"):
        return pd.DataFrame(index=calendar, columns=fields, dtype=float)
    days = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    prices = frame.set_index(days)
    prices = prices.loc[~days.duplicated(keep=False).to_numpy()].reindex(calendar)
    quotes = prices.reindex(columns=fields).apply(pd.to_numeric, errors="coerce").astype(float)
    valid = (np.isfinite(quotes) & (quotes > 0)).all(axis=1)
    valid &= (quotes.high == quotes.max(axis=1)) & (quotes.low == quotes.min(axis=1))
    if "volume" in prices:
        volume = pd.to_numeric(prices["volume"], errors="coerce")
        valid &= prices.volume.isna() | ((volume > 0) & np.isfinite(volume))
    return quotes.where(valid)


def _signal(frame, calendar, ma_gate, donchian, er_min, atr_mult):
    quotes = _quotes(frame, calendar)
    close = quotes.close
    fast, slow = close.rolling(20).mean(), close.rolling(ma_gate).mean()
    er = efficiency_ratio(close, 30)
    volatility = atr(quotes, 14)
    prior_high = quotes.high.shift(1).rolling(donchian).max()
    # 允许稳步上行但盘中高点较高的标的连续两次以收盘新高确认趋势。
    new_close = close > close.shift(1).rolling(donchian).max()
    breakout = (close > prior_high) | (new_close & new_close.shift(1, fill_value=False))
    ready = slow.notna() & prior_high.notna() & er.notna()
    trend = (close > fast) & (fast > slow) & (er >= er_min)
    enter = ready & trend & breakout

    active = np.zeros(len(calendar), dtype=bool)
    trail = peak = break_line = None
    for i, (px, ma, spread, trigger) in enumerate(zip(
            close.to_numpy(), slow.to_numpy(), volatility.to_numpy(), enter.to_numpy())):
        if not np.isfinite(px):
            trail = None
        elif trail is not None:
            # 比较昨日已知的止损线，不能让当日波动扩大把止损线往下推。
            if px <= trail or px <= ma:
                break_line = trail
                trail = None
            else:
                peak = max(peak, px)
                trail = max(trail, peak - atr_mult * spread)
        elif trigger:
            peak, trail = px, px - atr_mult * spread
        active[i] = trail is not None

    was_active = len(active) > 1 and active[-2]
    if frame.attrs.get("is_proxy"):
        state, reason = "proxy", "指数代理缺少可交易价格"
    elif pd.isna(close.iloc[-1]):
        state, reason = "missing", "当日行情缺失、重复或无效，暂停信号"
    elif active[-1]:
        if was_active:
            state, reason = "hold", "收盘仍在移动止损线和长均线上方"
        elif close.iloc[-1] > prior_high.iloc[-1]:
            state, reason = "enter", "趋势确认，收盘突破前期最高价"
        else:
            state, reason = "enter", "趋势确认，连续两日创收盘新高"
    elif was_active:
        trail = break_line
        state = "exit"
        reason = "收盘触及移动止损线" if close.iloc[-1] <= trail else "收盘跌至长均线或以下"
    elif pd.isna(slow.iloc[-1]) or pd.isna(prior_high.iloc[-1]):
        state, reason = "warmup", "连续有效交易日不足"
    elif not trend.iloc[-1]:
        state, reason = "watch", "均线趋势或效率未确认"
    else:
        state, reason = "watch", "等待突破确认"

    values = dict(close=close, ma_fast=fast, ma_slow=slow, prior_high=prior_high,
                  atr=volatility, er=er)
    latest = {k: float(s.iloc[-1]) if np.isfinite(s.iloc[-1]) else None for k, s in values.items()}
    last = close.last_valid_index()
    return active, dict(state=state, reason=reason, trail=float(trail) if trail is not None else None,
                        last_bar=str(last.date()) if last is not None else None, **latest)


def _run(bars, calendar, params):
    calendar = pd.DatetimeIndex(calendar)
    if not calendar.is_unique or not calendar.is_monotonic_increasing or calendar.hasnans:
        raise ValueError("交易日历必须严格递增且日期有效")
    ma_gate, donchian = params.get("ma_gate", 60), params.get("donchian", 20)
    er_min, atr_mult = params.get("er_min", 0.30), params.get("atr_mult", 4.0)
    cap = params.get("max_weight", 1.0)
    if not (ma_gate > 20 and donchian > 0 and 0 <= er_min <= 1
            and 0 < atr_mult < np.inf and 0 <= cap <= 1):
        raise ValueError("波段参数越界，请检查均线、突破窗口、效率、ATR 倍数及单品种权重上限")
    if calendar.empty or not bars:
        return pd.DataFrame(index=calendar, columns=list(bars), dtype=float), []

    active, details = {}, []
    for code, frame in bars.items():
        active[code], detail = _signal(frame, calendar, ma_gate, donchian, er_min, atr_mult)
        details.append(dict(code=code, date=str(calendar[-1].date()), **detail))
    flags = pd.DataFrame(active, index=calendar)
    weights = flags.div(flags.sum(axis=1).clip(lower=1), axis=0).clip(upper=cap)
    # 多个等权小数相加可能略大于 1，消除浮点累计导致的超额。
    weights = weights.div(weights.sum(axis=1).clip(lower=1), axis=0)
    for row in details:
        row["weight"] = float(weights[row["code"]].iloc[-1])
    return weights, details


def swing_weights(bars: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
                  params: dict) -> pd.DataFrame:
    """有效标的等权，单品种受 max_weight 约束，剩余为现金。供下个交易日执行。"""
    return _run(bars, calendar, params)[0]


def explain_swing(bars: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
                  params: dict) -> list[dict]:
    """解释最后一个收盘日的目标及依据。状态为模型信号，不代表实际成交。"""
    return _run(bars, calendar, params)[1]
