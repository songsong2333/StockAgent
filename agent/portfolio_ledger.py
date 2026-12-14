"""前瞻账户按收盘日追加结算。两个账户的状态、成交、净值在同一事务中保存。"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from backtest.portfolio import performance, settle


ACCOUNTS = ("baseline", "adaptive")


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _quote_keys(bars, codes, dates):
    # 只指纹化成交、估值实际使用的列，顺序与字典和输入表列序无关。
    fields = ["open", "close", "raw_open", "raw_close", "volume"]
    matrices = [bars[c].set_index("date").reindex(index=dates, columns=fields).to_numpy(dtype="<f8")
                for c in sorted(codes)]
    values = np.concatenate(matrices, axis=1)
    values[np.isnan(values)] = np.nan
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in values]


def _records(frame, fills, states):
    trades = {}
    for row in fills.itertuples(index=False):
        trade = dict(row._asdict(), date=str(row.date.date()), signal_date=str(row.signal_date.date()))
        trades.setdefault(trade["date"], []).append(trade)
    for day, values in zip(frame.index.strftime("%Y-%m-%d"), frame.to_dict("records")):
        yield {"daily": values, "fills": trades.get(day, []), "state": states[day]}


def _account_summary(rows, key):
    last = rows[-1][key]
    state = last["state"]
    equity = last["daily"]["equity"]
    positions = []
    for code, units, mark in zip(state["codes"], state["units"], state["marks"]):
        if units > 0:
            positions.append({"code": code, "value": units * mark, "weight": units * mark / equity})
    peak = max(r[key]["daily"]["equity"] for r in rows)
    return dict(equity=equity, cash=state["cash"], positions=positions,
                pending=[c for c, flag in zip(state["codes"], state["pending"]) if flag],
                drawdown=equity / peak - 1, last_fills=last["fills"])


def _summary(rows, revisions, pending_reason):
    n = max(0, len(rows) - 1)
    out = {"locked_sessions": n, "sessions": n, "revisions": revisions,
           "pending_reason": pending_reason, "locked_through": None, "accounts": {}}
    if not rows:
        return out
    out.update(start=rows[0]["day"], locked_through=rows[-1]["day"])
    dates = pd.DatetimeIndex([r["day"] for r in rows])
    for key in ACCOUNTS:
        out["accounts"][key] = _account_summary(rows, key)
        if n:
            metrics = performance(pd.DataFrame([r[key]["daily"] for r in rows], index=dates))
            metrics["traded_codes"] = sorted({trade["code"] for r in rows for trade in r[key]["fills"]})
            metrics["full_year"] = bool(dates[-1] >= dates[0] + pd.DateOffset(years=1))
            if not metrics["full_year"]:
                metrics["cagr"] = None
            out[key] = metrics
    return out


def settle_forward(folder, cfg, bars, stocks, dates, recorded, rebalance_dates, pending_reason):
    """历史价格更正仅作提示，既有净值、成交和挂单不随当期行情重算。"""
    file = folder / "ledger.sqlite3"
    if not file.exists() and (not recorded or pending_reason):
        return _summary([], [], pending_reason)
    if not recorded or dates.empty:
        raise ValueError("前瞻账本缺少原始信号，无法继续结算")
    day_keys = dates.strftime("%Y-%m-%d").tolist()
    quote_keys = _quote_keys(bars, next(iter(recorded.values()))["baseline"], dates)
    signals = [hashlib.sha256(_encode(recorded[d]).encode()).hexdigest() if d in recorded else ""
               for d in dates]
    with closing(sqlite3.connect(file, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS ledger (
            day TEXT PRIMARY KEY, quote_key TEXT NOT NULL, signal_key TEXT NOT NULL,
            payload TEXT NOT NULL)""")
        rows, revisions = [], []
        for i, (day, quote_key, signal_key, payload) in enumerate(db.execute(
                "SELECT day, quote_key, signal_key, payload FROM ledger ORDER BY day")):
            if i >= len(dates) or day_keys[i] != day or signals[i] != signal_key:
                raise ValueError(f"{day} 已结算的交易日历或留档信号发生改变，停止续算")
            if quote_key != quote_keys[i]:
                revisions.append(day)
            rows.append({"day": day, **json.loads(payload)})
        offset = len(rows)
        if not pending_reason and offset < len(dates):
            # 保留上一收盘作为次日交易锚点。续算只返回新行。
            suffix = dates[max(0, offset - 1):]
            fresh = {}
            for key in ACCOUNTS:
                targets = pd.DataFrame({d: row[key] for d, row in recorded.items()}).T.sort_index()
                frame, fills, states = settle(
                    bars, targets.reindex(suffix, method="ffill"), stocks, cfg["capital"], cfg["costs"],
                    etf_limits=cfg["etf_open_limits"], rebalance_dates=rebalance_dates,
                    initial=rows[-1][key]["state"] if rows else None)
                if not frame.index.equals(dates[offset:]):
                    raise ValueError(f"{key} 新增交易日不完整，未写入结算记录")
                fresh[key] = list(_records(frame, fills, states))
            for i in range(offset, len(dates)):
                data = {key: fresh[key][i - offset] for key in ACCOUNTS}
                db.execute("INSERT INTO ledger VALUES(?, ?, ?, ?)",
                           (day_keys[i], quote_keys[i], signals[i], _encode(data)))
                rows.append({"day": day_keys[i], **data})
        return _summary(rows, revisions, pending_reason)


def export_ledger(root, out, forward):
    """为本次报告导出截至锁定日的净值和成交，不包含重算的回测交易。"""
    if not forward or not forward.get("locked_through"):
        return
    path = root / "forward" / forward["version"] / "ledger.sqlite3"
    daily, fills = [], []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for day, raw in db.execute("SELECT day, payload FROM ledger WHERE day <= ? ORDER BY day",
                                   (forward["locked_through"],)):
            data = json.loads(raw)
            for key in ACCOUNTS:
                daily.append({"date": day, "strategy": key, **data[key]["daily"]})
                fills.extend({"strategy": key, **row} for row in data[key]["fills"])
    if len(daily) != (forward["locked_sessions"] + 1) * len(ACCOUNTS):
        raise ValueError("已锁定前瞻交易日与报告不一致")
    pd.DataFrame(daily).to_csv(out / "forward_daily.csv", index=False)
    columns = ["strategy", "signal_date", "date", "code", "side", "raw_open", "amount", "cost"]
    pd.DataFrame(fills, columns=columns).to_csv(out / "forward_trades.csv", index=False)
