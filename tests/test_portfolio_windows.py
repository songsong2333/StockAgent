"""滚动窗口从现金启动，交易费、跳空和未满期窗口有明确归属。"""
import pandas as pd
import pytest

from backtest.portfolio_windows import audit_windows, window_summary


def sample():
    days = pd.bdate_range("2020-12-01", "2024-03-12")
    quotes = pd.DataFrame(dict(date=days, raw_open=10., open=10., raw_close=10., close=10.))
    costs = dict(commission=0., minimum=10., slippage=0., sell_tax=0., lot=100)
    cfg = dict(capital=10000, costs=costs, etf_open_limits={}, target_cagr=.1, max_drawdown=.15)
    return cfg, {"510300": quotes}, {}, pd.DataFrame({"510300": .5}, index=days)


def test_new_cash_accounts_for_every_month_only_when_complete():
    cfg, bars, stocks, targets = sample()
    rows = audit_windows(cfg, bars, stocks, targets, "2021-01-05")
    summary = window_summary(rows)
    assert [(s["months"], s["n"]) for s in summary] == [(12, 27), (36, 3)]
    assert all(r["fees"] == 10 and r["trades"] == 1 for r in rows)
    assert all(r["total_return"] == pytest.approx(-.001) for r in rows)
    assert all(s["passed"] == 0 for s in summary)
    assert rows[0]["signal"] == "2021-01-04" and rows[0]["start"] == "2021-01-05"
    assert all(pd.Timestamp(r["end"]) >= pd.Timestamp(r["signal"]) + pd.DateOffset(months=r["months"])
               for r in rows)
    assert audit_windows(cfg, bars, stocks, targets, "2023-04-03") == []


def test_starting_from_cash_excludes_first_overnight_jump_and_all_future_prices():
    cfg, bars, stocks, targets = sample()
    quote = bars["510300"]
    quote.loc[quote.date >= "2021-01-05", ["open", "close", "raw_open", "raw_close"]] = 15.
    rows = audit_windows(cfg, bars, stocks, targets, "2021-01-05", months=(12,))
    # 首次开盘涨价只改变买入数量和后续再平衡，账户不能赚到建仓前的涨幅。
    assert rows[0]["total_return"] == pytest.approx(-rows[0]["fees"] / cfg["capital"])
    cut = pd.Timestamp(rows[1]["end"])
    prefix = audit_windows(cfg, bars, stocks, targets.loc[:cut], "2021-01-05", months=(12,))
    assert prefix == rows[:2]


def test_no_cherry_picking_empty_cash_windows():
    cfg, bars, stocks, targets = sample()
    rows = audit_windows(cfg, bars, stocks, targets * 0, "2021-01-05")
    assert len(rows) == 30
    assert all(not r["passed"] and r["trades"] == 0 and r["total_return"] == 0 for r in rows)
    assert window_summary([]) == []
