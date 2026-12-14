"""锁定收盘及未成交指令，验证逐次结算与连续模拟完全一致。"""
import json

import numpy as np
import pandas as pd
import pytest

from backtest.portfolio import settle, simulate


DAYS = pd.bdate_range("2025-03-26", periods=8)
COSTS = dict(lot=100, minimum=5., slippage=.001, commission=.00025, sell_tax=.0005)
FREE = dict(COSTS, minimum=0., slippage=0., commission=0., sell_tax=0.)


def _prices(prices, factor=1., basis="hfq"):
    raw = np.asarray(prices, dtype=float)
    bars = pd.DataFrame(dict(date=DAYS[:len(raw)], open=raw * factor, close=raw * factor,
                             raw_open=raw, raw_close=raw, volume=100.))
    bars.attrs["basis"] = basis
    return bars


def _copy(state):
    return json.loads(json.dumps(state, allow_nan=False, sort_keys=True))


@pytest.mark.parametrize("ends", [[0, 1, 2, 3, 4, 5, 6, 7], [1, 4, 7], [2, 3, 6, 7]])
@pytest.mark.parametrize("quarterly", [True, False])
def test_json_resumption_equals_continuous_simulation(ends, quarterly):
    # 组合换仓时原股跌停，后续两天缺行情。跨季度初与拆股日，需保留未完成的买卖。
    bars = {
        "600001": _prices([10, 10, 9, 9, 9, 9.2, 9.3, 9.2]).drop(index=[3, 4]),
        "510300": _prices([10, 10, 10, 10, 8, 4, 5, 5.4], [1, 1, 1, 1, 1, 2, 2, 2]),
    }
    weights = pd.DataFrame({"600001": [.7, 0, 0, 0, 0, 0, .25, .25],
                            "510300": [0, .9, .9, .9, .9, .9, .50, .50]}, index=DAYS)
    args = ({"600001"}, 100000., COSTS)
    kwargs = {"rebalance_dates": None if quarterly else {DAYS[2], DAYS[5]}}
    expected, fills = simulate(bars, weights, *args, **kwargs)
    complete, complete_fills, states = settle(bars, weights, *args, **kwargs)
    pd.testing.assert_frame_equal(complete, expected, check_exact=True)
    pd.testing.assert_frame_equal(complete_fills, fills, check_exact=True)
    assert states[str(DAYS[0].date())]["first"]
    assert states[str(DAYS[3].date())]["raw_close"][0] is None
    assert states[str(DAYS[3].date())]["pending"] == [True, True]

    initial = None
    frames, trades, snapshots = [], [], {}
    for end in ends:
        start = 0 if initial is None else DAYS.get_loc(initial["date"])
        target = weights.iloc[start:end + 1].copy()
        sources = {code: df[df.date <= DAYS[end]].copy() for code, df in bars.items()}
        if initial is not None:
            target = target.iloc[:, ::-1]
            target.iloc[0] = 0.0  # 重算修订不能改变已存档的挂单
            for code, df in sources.items():
                df.loc[df.date <= DAYS[start], ["raw_open", "raw_close", "open", "close"]] *= 1.25
        before = _copy(initial)
        piece, orders, state = settle(sources, target, *args, initial=initial, **kwargs)
        assert initial == before
        frames.append(piece)
        if not orders.empty:
            trades.append(orders)
        assert not snapshots.keys() & state.keys()
        snapshots.update(state)
        initial = _copy(state[str(DAYS[end].date())])
    assert snapshots == states
    pd.testing.assert_frame_equal(pd.concat(frames), expected, check_exact=True)
    pd.testing.assert_frame_equal(pd.concat(trades, ignore_index=True), fills, check_exact=True)


def test_qfq_anchor_rebase_or_price_revision():
    dates = DAYS[:4]
    bars = {"510300": _prices([10., 10., 10.5, 11.], basis="qfq")}
    weights = pd.DataFrame({"510300": [1., 1., 0., 0.]}, index=dates)
    ledger, orders, states = settle(bars, weights, set(), 10000, FREE)
    resumed = _copy(states[str(dates[1].date())])
    for revised in (_prices([10., 10., 10.5, 11.], .5, "qfq"),
                    _prices([20., 20., 10.5, 11.], 1., "qfq")):
        frame, fills, snapshots = settle({"510300": revised}, weights.iloc[1:], set(),
                                         10000, FREE, initial=resumed)
        pd.testing.assert_frame_equal(frame, ledger.iloc[2:], check_exact=True)
        pd.testing.assert_frame_equal(fills, orders.iloc[1:].reset_index(drop=True), check_exact=True)
        assert snapshots == {k: v for k, v in states.items() if k > resumed["date"]}
    for invalid in (bars["510300"].iloc[2:], _prices([10., 12., 10.5, 11.], .8, "qfq")):
        with pytest.raises(ValueError, match="前复权"):
            settle({"510300": invalid}, weights.iloc[1:], set(), 10000, FREE, initial=resumed)


def test_resume_requires_matching_state_and_avoids_double_bookings():
    weights = pd.DataFrame({"510300": .5}, index=DAYS[:3])
    bars = {"510300": _prices([10., 10., 12.])}
    _, _, states = settle(bars, weights, set(), 10000, FREE)
    last = states[str(DAYS[2].date())]
    frame, orders, states = settle(bars, weights.tail(1), set(), 10000, FREE, initial=last)
    assert frame.empty and orders.empty and not states
    for change in (dict(codes=["000001"]), dict(basis=["qfq"]), dict(cash=-1),
                   dict(units=[float("nan")]), dict(pending=[1]), dict(marks=[]),
                   dict(target=[1.1]), dict(date="2025-01-01")):
        with pytest.raises(ValueError):
            settle(bars, weights.tail(1), set(), 10000, FREE, initial={**last, **change})


def test_omitted_history_and_revised_today_close_cannot_alter_order_size():
    dates = DAYS[:3]
    weights = pd.DataFrame({"510300": [.5, 0., 0.]}, index=dates)
    prices = _prices([10., 11., 12.])
    _, _, states = settle({"510300": prices}, weights.iloc[:1], set(), 10000, FREE)
    initial = states[str(dates[0].date())]
    new_prices = prices.iloc[1:].copy()
    new_prices.loc[1, ["close", "raw_close"]] = 99.
    _, fills, _ = settle({"510300": new_prices}, weights, set(), 10000, FREE, initial=initial)
    assert fills.amount.tolist() == [5500., 6000.]


@pytest.mark.parametrize("basis", ["qfq", "hfq", "total_return"])
def test_split_after_suspension_uses_last_valid_price_reference(basis):
    dates = DAYS[:6]
    frame = _prices([10., 10., 10., 10., 11., 12.], basis=basis)
    frame.loc[2:3, "volume"] = 0
    weights = pd.DataFrame({"510300": [1., 1., 1., 1., 0., 0.]}, index=dates)
    ledger, orders, states = settle({"510300": frame}, weights, set(), 10000, FREE)
    initial = states[str(dates[3].date())]
    assert initial["references"]["510300"] == [str(dates[1].date()), 10.]
    revised = frame.copy()
    revised[["open", "close"]] *= .5
    current, fills, snapshots = settle({"510300": revised}, weights.iloc[3:], set(),
                                       10000, FREE, initial=_copy(initial))
    pd.testing.assert_frame_equal(current, ledger.iloc[4:], check_exact=True)
    pd.testing.assert_frame_equal(fills, orders.iloc[1:].reset_index(drop=True), check_exact=True)
    assert snapshots[str(dates[4].date())] == states[str(dates[4].date())]


def test_revising_a_close_does_not_rescale_subsequent_quotes():
    dates = DAYS[:3]
    prices = _prices([10., 10., 10.5])
    weights = pd.DataFrame({"510300": 1.}, index=dates)
    _, _, states = settle({"510300": prices}, weights, set(), 10000, FREE)
    initial = states[str(dates[1].date())]
    prices.loc[1, "close"] = 123.
    current, _, _ = settle({"510300": prices}, weights.iloc[1:], set(), 10000, FREE, initial=initial)
    assert current.equity.tolist() == [10500.]
