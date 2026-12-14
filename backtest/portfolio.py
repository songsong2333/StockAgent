"""两类策略共用现金账户。信号日收盘确定预算，最早在下一交易日开盘成交。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def trade_calendar(bars, benchmark, as_of):
    """以真实基准 ETF 日期为交易日历，日历不得依赖未来的标的存活情况。"""
    if benchmark not in bars or bars[benchmark].attrs.get("is_proxy"):
        raise ValueError("缺少可交易基准 ETF 日线")
    dates = pd.DatetimeIndex(bars[benchmark].date).normalize()
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("基准 ETF 日期必须有效、升序且唯一")
    return dates[dates <= pd.Timestamp(as_of)]


def simulate(bars, targets, stocks, capital, costs, *, quarterly=True, etf_limits=None,
             rebalance_dates=None):
    """复权单位跟踪持仓收益，原始价格确定整手数量。停牌不成交，持仓延用最后估值。

    调仓只发生在目标改变或季度首日信号之后。rebalance_dates 可显式指定调仓信号日，
    替代季度日历。波段变化不触发无关持仓交易。
    收盘定量，次日开盘现金不足时按整手缩减。卖出先行，禁止融资及做空。
    """
    return _simulate(bars, targets, stocks, capital, costs, quarterly=quarterly,
                     etf_limits=etf_limits, rebalance_dates=rebalance_dates)


def settle(bars, targets, stocks, capital, costs, *, etf_limits=None, rebalance_dates=None,
           initial=None):
    """按收盘日保存结算状态，返回本次新增日期的净值、成交和状态。

    首次运行以现金开户。续算时 targets 首行须为 initial 对应的收盘日，
    该日价格、目标与待执行指令以存档为准，输出从下个交易日开始。
    """
    if not isinstance(targets.index, pd.DatetimeIndex) or not targets.index.equals(targets.index.normalize()):
        raise ValueError("结算需要日级交易日历")
    states = {}
    if initial is not None:
        if targets.empty or str(targets.index[0].date()) != initial.get("date"):
            raise ValueError("续算的起始日与上次结算日期不一致")
        codes = initial.get("codes", [])
        if len(set(codes)) != len(codes) or set(codes) != set(targets.columns):
            raise ValueError("续算的标的与上次结算不一致")
        targets = targets.loc[:, codes]
    frame, fills = _simulate(bars, targets, stocks, capital, costs, quarterly=True,
                             etf_limits=etf_limits, rebalance_dates=rebalance_dates,
                             initial=initial, states=states)
    return frame, fills, states


def _price_scale(code, frame, basis, day, raw, mark):
    """在最近一个有效收盘日验证复权价格是否整体重标，保留原仓位的计价单位。"""
    point = pd.Timestamp(day)
    quote = frame.loc[point] if point in frame.index else None
    if quote is None or not all(pd.notna(x) and np.isfinite(x) and x > 0
                                for x in (raw, quote.close, quote.raw_close)):
        if basis == "qfq":
            raise ValueError(f"{code} 前复权续算缺少上次收盘日的价格参照")
        return 1.
    old_factor = mark / raw
    new_factor = quote.close / quote.raw_close
    if np.isclose(old_factor, new_factor, rtol=1e-12, atol=0):
        return 1.
    # 单独更正历史收盘价不能据此推断整条价格链发生缩放。核对同日开盘使用的因子。
    coherent = np.isclose(quote.open, quote.raw_open * new_factor, rtol=1e-10, atol=0)
    if not coherent or quote.raw_close != raw:
        if basis == "qfq" or coherent:
            raise ValueError(f"{code} 价格链 {basis} 无法对齐存档单位，需核对原价与前复权、后复权因子")
        return 1.
    return old_factor / new_factor


def _restore(initial, indexed, basis, opens, close, raw_close):
    """恢复上一收盘。停牌时沿用最后有效估值及其对应的原价参照。"""
    n = len(basis)
    try:
        cash = float(initial["cash"])
        units, marks, raw, target = (np.array(initial[key], dtype=float)
                                     for key in ("units", "marks", "raw_close", "target"))
        pending = np.array(initial["pending"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("收盘状态缺失或格式错误") from exc
    if (not np.isfinite(cash) or cash < -1e-6 or initial.get("basis") != basis
            or pending.shape != (n,) or pending.dtype != bool
            or raw.shape != (n,) or np.isinf(raw).any()
            or any(x.shape != (n,) or not np.isfinite(x).all() or (x < 0).any()
                   for x in (units, marks, target))
            or target.sum() > 1.00000001):
        raise ValueError("收盘状态或价格口径无效")
    references = initial.get("references", {})
    for j, (code, method) in enumerate(zip(initial["codes"], basis)):
        if method not in ("qfq", "hfq", "total_return") or not marks[j]:
            continue
        day, px = references.get(code, (initial["date"], raw[j]))
        if day > initial["date"]:
            raise ValueError("价格参照晚于结算日")
        scale = _price_scale(code, indexed[code], method, day, px, marks[j])
        if scale != 1.:
            opens[:, j] *= scale
            close.iloc[:, j] *= scale
    close.iloc[0] = marks
    raw_close[0] = raw
    return cash, units, pending, target


def _simulate(bars, targets, stocks, capital, costs, *, quarterly, etf_limits, rebalance_dates,
              initial=None, states=None):
    dates, codes = targets.index, list(targets.columns)
    weights = targets.to_numpy(dtype=float, copy=initial is not None)
    if (not dates.is_unique or not dates.is_monotonic_increasing or targets.columns.has_duplicates
            or not np.isfinite(weights).all() or (weights < 0).any()
            or (weights.sum(axis=1) > 1.00000001).any()):
        raise ValueError("日期、标的或组合权重无效")
    lot = costs["lot"]
    if (not isinstance(lot, int) or lot < 1 or not np.isfinite(capital) or capital <= 0
            or any(not np.isfinite(v) or v < 0 for v in costs.values())):
        raise ValueError("本金、交易单位或成本无效")

    def matrix(field):
        return pd.DataFrame({c: indexed[c][field] for c in codes}, index=dates).astype(float)

    if any(bars[c].attrs.get("is_proxy") for c in codes):
        raise ValueError("不能按指数点位模拟成交")
    indexed = {c: bars[c].set_index("date") for c in codes}
    close = matrix("close")
    opens, raw_open, raw_close = (matrix(key).to_numpy(copy=initial is not None)
                                  for key in ("open", "raw_open", "raw_close"))
    tradeable = np.isfinite(opens) & (opens > 0) & np.isfinite(raw_open) & (raw_open > 0)
    for j, code in enumerate(codes):
        if "volume" in indexed[code]:
            volume = indexed[code].volume.reindex(dates)
            tradeable[:, j] &= (volume.isna() | (volume > 0)).to_numpy()
            close.loc[volume <= 0, code] = np.nan
    basis = [bars[c].attrs.get("basis") for c in codes]
    cash, units = float(capital), np.zeros(len(codes))
    pending = np.zeros(len(codes), dtype=bool)
    offset = int(initial is not None)
    references = {}
    if initial is not None:
        cash, units, pending, weights[0] = _restore(initial, indexed, basis, opens, close, raw_close)
        references.update(initial.get("references", {}))
    marks = close.where(np.isfinite(close) & (close > 0)).ffill().fillna(0).to_numpy()
    is_stock = np.array([c in stocks for c in codes], dtype=bool)
    etf_limits = etf_limits or {}
    limits = [(.195 if c.startswith(("30", "68")) else .095) if c in stocks
              else etf_limits.get(c, np.inf) for c in codes]
    if rebalance_dates is None:
        rebalance = quarterly & ~dates.to_period("Q").duplicated()
    else:
        rebalance = dates.isin(rebalance_dates)
    rows, trades = [], []
    for i in range(offset, len(dates)):
        day = dates[i]
        turnover, fees, orders, blocked = 0., 0., 0, 0
        if i:
            target = weights[i - 1]
            prev = units * marks[i - 1]
            equity = cash + prev.sum()
            delta = target * equity - prev
            # 先卖后买，同方向按预算变化绝对值排序，避免依赖字典插入顺序。
            ids = sorted(np.flatnonzero(pending), key=lambda j: (delta[j] > 0, -abs(delta[j]), codes[j]))
            sale_pending = False
            for j in ids:
                px = raw_close[i - 1, j]
                full_exit = target[j] == 0
                sell = full_exit or delta[j] < 0
                if not tradeable[i, j] or (not full_exit and (not np.isfinite(px) or px <= 0)):
                    blocked += 1
                    sale_pending |= sell
                    continue
                # 仅用已知前收及开盘价；日线无法判断排队成交情况。
                if marks[i - 1, j] > 0:
                    gap = opens[i, j] / marks[i - 1, j] - 1
                    cutoff = limits[j]
                    if day < pd.Timestamp("2020-08-24") and (codes[j].startswith("30") or codes[j] == "159915"):
                        cutoff = min(cutoff, .095) if np.isfinite(cutoff) else cutoff
                    if (sell and gap <= -cutoff) or (not sell and gap >= cutoff):
                        blocked += 1
                        sale_pending |= sell
                        continue
                opening_value = units[j] * opens[i, j]
                amount = (opening_value if full_exit else
                          int(abs(delta[j]) / px / lot) * lot * raw_open[i, j])
                pending[j] = False
                if sell:
                    amount = min(amount, opening_value)
                else:
                    affordable = min((cash - costs["minimum"]) / (1 + costs["slippage"]),
                                     cash / (1 + costs["slippage"] + costs["commission"]))
                    limit = int(affordable / raw_open[i, j] / lot) * lot * raw_open[i, j]
                    pending[j] = sale_pending and limit < amount
                    amount = min(amount, limit)
                if amount <= 1e-8:
                    continue
                fee = max(costs["minimum"], costs["commission"] * amount) + costs["slippage"] * amount
                if sell and is_stock[j]:
                    fee += costs["sell_tax"] * amount
                if sell and cash + amount < fee:
                    continue
                sign = -1 if sell else 1
                cash -= sign * amount + fee
                units[j] = max(0., units[j] + sign * amount / opens[i, j])
                if sell and opening_value - amount < 1e-7:
                    units[j] = 0.
                trades.append(dict(signal_date=dates[i-1], date=day, code=codes[j],
                                   side="sell" if sell else "buy", raw_open=raw_open[i, j],
                                   amount=amount, cost=fee))
                turnover += amount
                fees += fee
                orders += 1
        values = units * marks[i]
        if cash < -1e-6:
            raise ArithmeticError("现金余额为负")
        rows.append((cash + values.sum(), cash, turnover, fees, orders, blocked))
        # 收盘后合并未成交指令与新目标，次日开盘只执行这份已确认的指令。
        if i == 0 or rebalance[i]:
            pending[:] = True
        else:
            pending |= weights[i] != weights[i - 1]
        pending &= (weights[i] > 0) | (units > 0)
        if states is not None:
            stamp = str(day.date())
            raw = [float(v) if np.isfinite(v) and v > 0 else None for v in raw_close[i]]
            for code, px, mark in zip(codes, raw, close.iloc[i]):
                if px is not None and np.isfinite(mark) and mark > 0:
                    references[code] = [stamp, px]
            states[stamp] = dict(
                date=stamp, codes=codes, basis=basis, cash=float(cash), units=units.tolist(),
                marks=marks[i].tolist(), raw_close=raw, references=references.copy(),
                target=weights[i].tolist(), pending=pending.tolist(), first=i == 0,
                rebalance=bool(rebalance[i]))
    frame = pd.DataFrame(rows, index=dates[offset:],
                         columns=["equity", "cash", "amount", "fees", "trades", "blocked"])
    return frame, pd.DataFrame(trades, columns=["signal_date", "date", "code", "side", "raw_open", "amount", "cost"])


def performance(frame, start=None):
    """收盘到收盘的净收益。分段时包含第一天的交易成本和隔夜损益。"""
    first = 0 if start is None else int(frame.index.searchsorted(pd.Timestamp(start)))
    part = frame.iloc[first:]
    if len(part) < 2:
        return None
    anchor = max(0, first - 1)
    base = float(frame.equity.iloc[anchor])
    equity = frame.equity.iloc[anchor:]
    years = (part.index[-1] - frame.index[anchor]).days / 365.2425
    ratio = float(equity.iloc[-1] / base)
    return {
        "start": str(part.index[0].date()), "end": str(part.index[-1].date()),
        "years": years, "cagr": ratio ** (1 / years) - 1,
        "total_return": ratio - 1, "max_dd": float((equity / equity.cummax() - 1).min()),
        "fees": float(part.fees.sum()), "turnover": float(part.amount.sum() / base),
        "trades": int(part.trades.sum()), "blocked": int(part.blocked.sum()),
    }
