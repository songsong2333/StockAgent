"""固定历史信号，检验晚一至两个交易日响应的影响。"""
from __future__ import annotations

import pandas as pd

from backtest.portfolio import performance, simulate


def audit_delay(cfg, bars, stocks, fixed, adaptive, start):
    """顺延目标和季度调仓日。延后当晚按当时权益和前收重新定量，次日开盘成交。

    不重训策略，也不模拟原始委托挂单等待。样本外起点不变，承接延迟后的期初持仓。
    """
    dates = fixed.index
    if not dates.equals(adaptive.index):
        raise ValueError("固定配置与滚动实验的交易日历不一致")
    if start is None or (dates >= pd.Timestamp(start)).sum() < 2:
        return []
    quarter = ~dates.to_period("Q").duplicated()
    rows = []
    for strategy, targets in (("baseline", fixed), ("adaptive", adaptive)):
        for delay in (1, 2):
            delayed = targets.shift(delay, fill_value=0.)
            rebalance_dates = dates[delay:][quarter[:-delay]]
            ledger, _ = simulate(bars, delayed, stocks, cfg["capital"], cfg["costs"],
                                 etf_limits=cfg["etf_open_limits"], rebalance_dates=rebalance_dates)
            metrics = performance(ledger, start)
            passed = metrics["cagr"] >= cfg["target_cagr"] and -metrics["max_dd"] <= cfg["max_drawdown"]
            rows.append(dict(strategy=strategy, delay=delay, passed=passed, **metrics))
    return rows
