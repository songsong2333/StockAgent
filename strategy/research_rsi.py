"""日线研究快照。原始收盘价供展示，复权收益和 Wilder RSI 仅作观察。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _check_period(period):
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or period < 1:
        raise ValueError("RSI 周期必须是正整数")


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """以首 N 个涨跌的简单均值初始化，再按 1/N 平滑。遇到缺价重新预热。"""
    _check_period(period)
    prices = pd.to_numeric(close, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    result = np.full(len(prices), np.nan)
    previous = None
    count = 0
    gain = loss = 0.
    for i, price in enumerate(prices):
        if not math.isfinite(price) or price <= 0:
            previous, count, gain, loss = None, 0, 0., 0.
            continue
        if previous is not None:
            change = price - previous
            up, down = max(change, 0.), max(-change, 0.)
            if count < period:
                gain += up
                loss += down
                count += 1
                if count == period:
                    gain /= period
                    loss /= period
            else:
                gain += (up - gain) / period
                loss += (down - loss) / period
            if count == period:
                result[i] = 100 * (gain / (gain + loss)) if gain + loss > 0 else 50.
        previous = price
    return pd.Series(result, index=close.index, name="rsi")


def _prices(frame, day):
    """只读取截止日可见的日线，不用未来数据验证历史行。"""
    if "date" not in frame:
        raise ValueError("行情缺少日期")
    dates = pd.DatetimeIndex(pd.to_datetime(frame.date))
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Shanghai").tz_localize(None)
    data = frame.set_index(dates.normalize()).loc[dates.normalize() <= day].sort_index()
    if data.empty:
        return data
    if (frame.attrs.get("is_proxy") or "指数" in str(frame.attrs.get("source", ""))
            or "index" in str(frame.attrs.get("source", "")).lower()
            or ("is_proxy" in data and not data.is_proxy.isin([False, 0]).all())):
        raise ValueError("不接受指数代理行情")
    if frame.attrs.get("basis") not in {"qfq", "hfq", "total_return"}:
        raise ValueError("未确认复权口径")
    if not {"raw_close", "close"} <= set(data):
        raise ValueError("需要原始收盘价和复权收盘价")
    if data.index.has_duplicates:
        raise ValueError("同日行情重复")
    prices = data[["raw_close", "close"]].apply(pd.to_numeric, errors="coerce").astype(float)
    valid = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    if "volume" in data:
        volume = pd.to_numeric(data.volume, errors="coerce")
        valid &= data.volume.isna() | (np.isfinite(volume) & (volume > 0))
    return prices.where(valid)


def price_snapshot(bars: dict[str, pd.DataFrame], names: dict[str, str], as_of: str,
                   period: int = 14) -> list[dict]:
    """读取已收盘行情。传入全池，按可见日线的日期并集识别断档，不推算节假日。

    缺价、停牌后的首个收益不跨日拼接。落后全池末日或滞后超过四个自然日
    的标的仅给出历史原价。return_1d 为小数，超买/超卖按 70/30 描述。
    """
    _check_period(period)
    day = pd.Timestamp(as_of)
    if pd.isna(day):
        raise ValueError("请提供有效的行情截止日")
    if day.tzinfo is not None:
        day = day.tz_convert("Asia/Shanghai").tz_localize(None)
    day = day.normalize()
    rows, quotes = [], {}
    for code in dict.fromkeys([*names, *bars]):
        row = dict(code=code, name=names.get(code, code), date=None, price=None, return_1d=None,
                   rsi=None, rsi_prev=None, state="缺少行情", warnings=[])
        rows.append(row)
        try:
            prices = _prices(bars[code], day) if code in bars and not bars[code].empty else None
        except (ValueError, TypeError) as exc:
            row.update(state="口径不符", warnings=[str(exc)])
            continue
        if prices is None or prices.empty:
            row["warnings"].append("截止日及以前没有日线")
        else:
            quotes[code] = prices
    if not quotes:
        return rows

    panel = pd.DataFrame({c: p.close for c, p in quotes.items()}).sort_index()
    for row in rows:
        code = row["code"]
        if code not in quotes:
            continue
        prices = quotes[code]
        last = prices.index[-1]
        row["date"] = str(last.date())
        if pd.isna(prices.close.iloc[-1]):
            row.update(state="停牌或无效", warnings=["末日未成交或价格无效"])
            continue
        row["price"] = float(prices.raw_close.iloc[-1])
        if last < panel.index[-1] or (day - last).days > 4:
            row.update(state="行情过期", warnings=["行情滞后，仅显示历史原价"])
            continue
        close = panel[code]
        if len(close) > 1 and pd.notna(close.iloc[-2]):
            row["return_1d"] = float(close.iloc[-1] / close.iloc[-2] - 1)
        rsi = wilder_rsi(close, period)
        if pd.isna(rsi.iloc[-1]):
            row.update(state="数据不足", warnings=[f"需连续 {period + 1} 个有效收盘价，断档后重新预热"])
            continue
        value = float(rsi.iloc[-1])
        row.update(rsi=value, rsi_prev=float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else None,
                   state="超买" if value >= 70 else "超卖" if value <= 30 else "中性")
    return rows
