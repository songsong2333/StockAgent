"""Wilder 首期、复权拆分、停牌和历史截断测试，均用合成日线。"""
import json

import numpy as np
import pandas as pd
import pytest

from strategy.research_rsi import price_snapshot, wilder_rsi


def _bars(values):
    frame = pd.DataFrame({"date": pd.bdate_range("2025-01-02", periods=len(values)),
                          "close": values, "raw_close": values, "volume": 10.})
    frame.attrs["basis"] = "hfq"
    return frame


def test_wilder_seed_and_recursive_update():
    # 首三期涨幅合计 3、跌幅合计 1，第四期跌 2，平滑后上涨均值 2/3、下跌均值 8/9。
    prices = pd.Series([10., 12., 11., 12., 10.])
    values = wilder_rsi(prices, period=3)
    assert values.iloc[:3].isna().all()
    np.testing.assert_allclose(values.iloc[3:], [75., 100 * 3 / 7])
    close = pd.Series([10., 12., 11., 12., 10., np.nan, 8., 9., 8., 9.])
    values = wilder_rsi(close, period=3)
    assert values.iloc[5:9].isna().all() and values.iloc[9] == pytest.approx(200 / 3)


@pytest.mark.parametrize("values,expected,state", [
    (np.arange(1., 16.), 100., "超买"), (np.arange(15., 0., -1), 0., "超卖"),
    (np.full(15, 5.), 50., "中性")])
def test_boundaries_and_first_14_deltas(values, expected, state):
    frame = _bars(values)
    row, = price_snapshot({"000001": frame}, {"000001": "样本"}, str(frame.date.iloc[-1].date()))
    assert row["rsi"] == expected and row["rsi_prev"] is None
    assert row["state"] == state and row["name"] == "样本"
    assert row["price"] == values[-1] and not row["warnings"]
    short, = price_snapshot({"000001": frame}, {}, str(frame.date.iloc[-2].date()))
    assert short["rsi"] is None and short["warnings"]


def test_raw_price_adjusted_return_no_future_or_input_mutation():
    frame = _bars([10., 12., 11., 12., 10., 20.])
    frame.loc[4, "raw_close"] = 5.
    saved = frame.copy()
    day = str(frame.date.iloc[4].date())
    rows = price_snapshot({"A": frame}, {}, day, 3)
    assert rows == price_snapshot({"A": frame.iloc[:5]}, {}, day, 3)
    pd.testing.assert_frame_equal(frame, saved)
    row, = rows
    assert row["price"] == 5. and row["date"] == day
    assert row["return_1d"] == pytest.approx(10/12 - 1)
    assert row["rsi_prev"] == 75. and row["rsi"] == pytest.approx(100 * 3 / 7)


def test_missing_day_invalid_or_suspended_no_bridging_and_recovery():
    frame = _bars(np.arange(10., 20.))
    halt = frame.copy()
    halt.loc[5, "volume"] = 0
    bad = frame.copy()
    bad.loc[5, "close"] = np.inf
    data = {"calendar": frame, "gap": frame.drop(index=5), "halt": halt, "bad": bad}
    rows = price_snapshot(data, {}, str(frame.date.iloc[5].date()), 3)
    assert rows[1]["state"] == "行情过期"
    assert rows[2]["state"] == rows[3]["state"] == "停牌或无效"
    assert all(r["rsi"] is None for r in rows[1:])
    json.dumps(rows, allow_nan=False)
    for row in price_snapshot(data, {}, str(frame.date.iloc[6].date()), 3)[1:]:
        assert row["rsi"] is None and row["return_1d"] is None
    for row in price_snapshot(data, {}, str(frame.date.iloc[-1].date()), 3)[1:]:
        assert row["rsi"] == 100. and row["rsi_prev"] is None


def test_proxy_unknown_basis_missing_raw_and_stale():
    frame = _bars(np.arange(10., 30.))
    proxy, raw = frame.copy(), frame.copy()
    proxy.attrs["is_proxy"] = True
    raw.attrs["basis"] = "raw"
    quotes = {"proxy": proxy, "raw": raw, "missing": frame.drop(columns=["raw_close"]),
              "dup": pd.concat([frame, frame.tail(1)]), "old": frame}
    rows = price_snapshot(quotes, {"absent": "未采集"}, str((frame.date.iloc[-1] + pd.Timedelta(days=5)).date()))
    assert rows[0]["state"] == "缺少行情"
    assert all(r["state"] == "口径不符" and r["price"] is None for r in rows[1:-1])
    assert rows[-1]["state"] == "行情过期" and rows[-1]["price"] == 29.
    assert all(r["warnings"] and r["rsi"] is None and r["return_1d"] is None for r in rows)
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize("period", [0, -1, 3.5, True])
def test_bad_period(period):
    with pytest.raises(ValueError, match="周期"):
        price_snapshot({}, {}, "2025-01-01", period)


def test_wilder_rsi_stays_bounded_on_uptrend_with_pullbacks():
    values = np.linspace(100., 300., 60)
    values[::7] -= 5.
    rsi = wilder_rsi(pd.Series(values), 14).dropna()
    assert rsi.between(0, 100).all()
    assert rsi.iloc[-1] > 70
