"""组合执行回归。合成行情可手算，不读外部账户或市场数据。"""
import numpy as np
import pandas as pd
import pytest

from backtest.portfolio import performance, simulate, trade_calendar

DAYS = pd.bdate_range("2025-03-03", periods=6)
FEES = dict(commission=0.00025, minimum=5, slippage=0.001, sell_tax=0.0005, lot=100)
FREE = dict(commission=0, minimum=0, slippage=0, sell_tax=0, lot=100)


def _bars(opens, closes=None, factor=1, volume=1000):
    opens = np.array(opens, dtype=float)
    closes = opens if closes is None else np.array(closes, dtype=float)
    return pd.DataFrame({"date": DAYS[:len(opens)], "open": opens * factor, "close": closes * factor,
                         "raw_open": opens, "raw_close": closes, "volume": volume})


@pytest.mark.parametrize("code,tax", [("600001", 2.775), ("510300", 0)])
def test_next_open_raw_lots_adjusted_equity_and_costs(code, tax):
    # 前收 10 元，5000 元预算确定 500 股。第三天模拟一拆二，清仓时按 1000 股估值。
    bars = {code: _bars([10, 10.5, 5.55], [10, 10.8, 5.55], factor=[2, 2, 4])}
    target = pd.DataFrame({code: [0.5, 0., 1.]}, index=DAYS[:3])
    ledger, fills = simulate(bars, target, {"600001"}, 10000, FEES)
    assert list(fills.signal_date) == list(DAYS[:2])
    assert list(fills.date) == list(DAYS[1:3])
    assert list(fills.side) == ["buy", "sell"]
    np.testing.assert_allclose(fills.amount, [5250, 5550])
    np.testing.assert_allclose(fills.cost, [10.25, 10.55 + tax])
    np.testing.assert_allclose(ledger.equity, [10000, 10139.75, 10279.20 - tax])
    assert ledger.cash.iloc[-1] == pytest.approx(ledger.equity.iloc[-1])


def test_insufficient_cash_rounds_down_with_proportional_commission():
    target = pd.DataFrame({"510300": [1., 1.]}, index=DAYS[:2])
    ledger, fills = simulate({"510300": _bars([10, 12])}, target, set(),
                             10000, {**FEES, "commission": 0.01})
    assert fills.amount.tolist() == [9600]
    assert fills.cost.iloc[0] == pytest.approx(105.6)
    assert ledger.cash.iloc[-1] == pytest.approx(294.4)


def test_limit_prices_block_entry_and_exit_until_next_open():
    bars = {"600001": _bars([10, 11, 11, 9.9, 10])}
    target = pd.DataFrame({"600001": [0.5, 0.5, 0., 0., 0.]}, index=DAYS[:5])
    ledger, fills = simulate(bars, target, {"600001"}, 10000, FREE)
    assert list(ledger.blocked) == [0, 1, 0, 1, 0]
    assert list(fills.date) == [DAYS[2], DAYS[4]]
    assert list(fills.side) == ["buy", "sell"]


@pytest.mark.parametrize("first_weight", [1., 0.6])
def test_suspended_exit_does_not_cancel_cash_constrained_switch(first_weight):
    bars = {"510300": _bars([10] * 5, volume=[100, 100, 0, 100, 100]),
            "515180": _bars([10] * 5)}
    target = pd.DataFrame({"515180": [0., 1., 1., 1., 1.], "510300": [first_weight, 0., 0., 0., 0.]},
                          index=DAYS[:5])
    ledger, fills = simulate(bars, target, set(), 10000, FREE)
    assert (ledger.cash >= 0).all() and ledger.blocked.iloc[2] >= 1
    assert fills.loc[fills.date == DAYS[3], "side"].tolist() == ["sell", "buy"]
    assert fills.loc[fills.code == "515180", "amount"].sum() == pytest.approx(10000)
    assert ledger.cash.iloc[-1] == 0


def test_suspension_retains_last_mark_and_exit_remains_a_sell():
    bars = {"510300": _bars([10, 10, 0, 11], volume=[100, 100, 0, 100])}
    target = pd.DataFrame({"510300": [0.5, 0., 0., 0.]}, index=DAYS[:4])
    ledger, fills = simulate(bars, target, set(), 10000, FREE)
    assert list(fills.side) == ["buy", "sell"]
    np.testing.assert_allclose(ledger.equity, [10000, 10000, 10000, 10500])


def test_date_alignment_and_future_rows_cannot_change_prior_fills():
    bars = {"510300": _bars([10, 10, 20, 11, 1, 100]).drop(index=2)}
    target = pd.DataFrame({"510300": [1., 1., 0., 0., 1., 0.]}, index=DAYS)
    frame, fills = simulate(bars, target, set(), 10000, FREE)
    short = {"510300": bars["510300"].loc[lambda x: x.date <= DAYS[3]]}
    prefix, old_fills = simulate(short, target.iloc[:4], set(), 10000, FREE)
    pd.testing.assert_frame_equal(prefix, frame.iloc[:4])
    pd.testing.assert_frame_equal(old_fills, fills[fills.date <= DAYS[3]])
    assert prefix.equity.tolist() == [10000, 10000, 10000, 11000]
    # 变更成交日收盘估值不能改变当日开盘成交。
    bars["510300"].loc[1, ["close", "raw_close"]] = 8.
    _, modified = simulate(bars, target, set(), 10000, FREE)
    pd.testing.assert_series_equal(fills.iloc[0], modified.iloc[0])


def test_benchmark_calendar_and_reject_proxy_assets():
    bars = {"510300": _bars([10] * 6), "515180": _bars([5] * 3)}
    assert trade_calendar(bars, "510300", DAYS[3]).equals(DAYS[:4])
    bars["515180"].attrs["is_proxy"] = True
    with pytest.raises(ValueError):
        trade_calendar(bars, "515180", DAYS[3])
    with pytest.raises(ValueError):
        simulate(bars, pd.DataFrame({"515180": 1.}, index=DAYS), set(), 10000, FEES)


@pytest.mark.parametrize("capital,weight", [(np.nan, 1.), (np.inf, 1.), (10000, -0.5),
                                           (10000, 1.2), (10000, np.nan)])
def test_invalid_capital_or_exposure_rejected(capital, weight):
    with pytest.raises(ValueError):
        simulate({"510300": _bars([10] * 3)}, pd.DataFrame({"510300": weight}, index=DAYS[:3]),
                 set(), capital, FEES)


def test_oos_performance_counts_first_overnight_move_and_fees():
    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-12-29"])
    ledger = pd.DataFrame({"equity": [1000, 900, 1100], "fees": [5, 5, 0], "amount": [600, 500, 0],
                           "trades": [1, 1, 0], "blocked": [0, 0, 1]}, index=dates)
    part = performance(ledger, "2024-01-01")
    assert part["cagr"] == pytest.approx(1.1 ** (365.2425 / 366) - 1)
    assert part["max_dd"] == pytest.approx(-0.10)
    assert (part["fees"], part["trades"], part["blocked"], part["turnover"]) == (5, 1, 1, 0.5)
