"""股票池敏感性检验。只改变候选股票集合，逐季重选，独立重放整个现金账户。"""
from __future__ import annotations

import pandas as pd

from backtest.portfolio import performance, simulate
from common import load_config, resolve_data_path
from strategy.long_value import allocate_value, quarterly_scores


def _pools(stocks, watchlist):
    watched = {str(item["code"]).zfill(6) for item in load_config(resolve_data_path(watchlist))["stocks"]}
    yield "all", "完整股票池", None, stocks
    yield "watchlist", "仅自选", None, {c: s for c, s in stocks.items() if c in watched}
    yield "extension", "仅行业扩充", None, {c: s for c, s in stocks.items() if c not in watched}
    for sector in sorted({s["sector"] for s in stocks.values()}):
        yield "exclude", f"剔除{sector}", sector, {c: s for c, s in stocks.items() if s["sector"] != sector}


def _held_before(fills, bars, start):
    """样本外可能只有期初延续仓位。按模拟器的复权单位核对历史成交。"""
    for code, trades in fills.loc[fills.date < start].groupby("code"):
        opening = bars[code].set_index("date").open
        units = trades.amount / trades.date.map(opening)
        if units.where(trades.side == "buy", -units).sum() > 1e-7:
            return True
    return False


def audit_universe(cfg, bars, reports, stocks, dates, tactical, start, *, scores=None):
    """使用相同的预热期、样本外首日、主方案预算、波段权重和费用假设。"""
    if start is None or (dates >= pd.Timestamp(start)).sum() < 2:
        return {"rows": [], "warning": "样本外区间不足，未进行股票池检验。"}
    if not dates.equals(tactical.index):
        raise ValueError("波段信号与回测交易日历不一致")
    start = pd.Timestamp(start)
    value, iteration = cfg["value"], cfg["iteration"]
    profile = iteration["profiles"][iteration["baseline"]]
    if scores is None:
        scores = quarterly_scores(bars, dates, reports, stocks, value)
    swing = tactical * profile["swing"]
    rows = []
    for kind, label, sector, pool in _pools(stocks, value["watchlist"]):
        core, _, _ = allocate_value(dates, scores, pool, value)
        targets = pd.concat([core * profile["value"], swing], axis=1)
        ledger, fills = simulate(bars, targets, pool, cfg["capital"], cfg["costs"],
                                 etf_limits=cfg["etf_open_limits"])
        metrics = performance(ledger, start)
        outside = fills.loc[fills.date >= start, "code"]
        stock_trades = int(outside.isin(pool).sum())
        exposure = bool(stock_trades) or _held_before(fills.loc[fills.code.isin(pool)], bars, start)
        issues = []
        if not exposure:
            issues.append("未形成个股仓，不能据此验证价值选股")
        elif not stock_trades:
            issues.append("仅延续期初个股仓，样本外没有个股成交")
        if not outside.isin(value["dividend"]).any():
            issues.append("样本外没有红利 ETF 成交")
        if not outside.isin(tactical.columns).any():
            issues.append("样本外没有波段成交")
        if metrics["years"] < iteration["min_oos_years"]:
            issues.append("样本外年数不足")
        passed = None if issues else (metrics["cagr"] >= cfg["target_cagr"]
                                      and -metrics["max_dd"] <= cfg["max_drawdown"])
        rows.append(dict(scenario=label, kind=kind, sector=sector, pool_size=len(pool),
                         stock_trades=stock_trades, stock_exposure=exposure,
                         passed=passed, note="。".join(issues), **metrics))
    return {"rows": rows, "warning": "行业扩充只含自选以外的股票。逐行业剔除包含未分类组。"
            "各情景共享历史区间，不能视作独立样本，也不能消除当前成分回看历史的偏差。"}
