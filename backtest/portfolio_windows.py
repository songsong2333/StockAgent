"""固定历史信号，变更开始投入的时间。每个起点均以现金开立独立模拟账户。"""
from __future__ import annotations

import pandas as pd

from backtest.portfolio import performance, simulate


def audit_windows(cfg, bars, stocks, targets, start, months=(12, 36)):
    """样本外首个信号日起每月抽样一次。各期限共用同一次成交模拟。"""
    dates = targets.index
    if start is None or len(dates) < 2:
        return []
    anchor = max(0, int(dates.searchsorted(pd.Timestamp(start))) - 1)
    signals = dates[anchor:]
    signals = signals[~signals.to_period("M").duplicated()]
    rows = []
    for signal in signals:
        ends = {m: dates.searchsorted(signal + pd.DateOffset(months=m)) for m in months}
        complete = {m: i for m, i in ends.items() if i < len(dates)}
        if not complete:
            break
        sample = targets.loc[signal:dates[max(complete.values())]]
        # 整段目标始终为零的标的不影响任何现金流。
        sample = sample.loc[:, sample.ne(0).any()]
        ledger, _ = simulate(bars, sample, stocks, cfg["capital"], cfg["costs"],
                             etf_limits=cfg["etf_open_limits"])
        for length, end in complete.items():
            metrics = performance(ledger.loc[:dates[end]], sample.index[1])
            if not metrics:
                continue
            passed = (metrics["cagr"] >= cfg["target_cagr"] and
                      -metrics["max_dd"] <= cfg["max_drawdown"])
            rows.append({"months": length, "signal": str(signal.date()), **metrics, "passed": passed})
    return rows


def window_summary(rows):
    """只统计完整区间。重叠区间不作独立概率解释。"""
    result = []
    for months in sorted({row["months"] for row in rows}):
        group = [r for r in rows if r["months"] == months]
        worst = min(group, key=lambda r: r["cagr"])
        deepest = min(group, key=lambda r: r["max_dd"])
        result.append({
            "months": months, "n": len(group), "passed": sum(row["passed"] for row in group),
            "median": float(pd.Series([r["cagr"] for r in group]).median()),
            "min_cagr": worst["cagr"], "worst_start": worst["start"], "worst_end": worst["end"],
            "max_dd": deepest["max_dd"], "drawdown_start": deepest["start"],
        })
    return result
