"""右侧波段的目标时序和缺失数据处理。所有行情均由测试生成。"""
import json

import numpy as np
import pandas as pd
import pytest

from strategy.right_side import explain_swing, swing_weights


def _bars(close, width=0.2):
    dates = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame({"date": dates, "open": close, "high": close + width,
                         "low": close - width, "close": close})


def test_breakout_is_close_signal_and_trail_cannot_loosen():
    prices = np.arange(100., 180.)
    prices[-1] -= 8  # 高于 MA60，但跌穿前一日移动止损
    df = _bars(prices)
    df.loc[78, "low"] -= 25  # ATR 突增不能降低止损线
    days = pd.DatetimeIndex(df.date)
    bars = {"A": df}
    weights = swing_weights(bars, days, {})
    assert weights.A.iloc[:59].eq(0).all()
    assert weights.A.iloc[59:-1].eq(1).all()
    assert weights.A.iloc[-1] == 0
    signals = [explain_swing(bars, days[:n], {})[0] for n in [59, 60, 78, 79, 80]]
    assert [row["state"] for row in signals] == ["warmup", "enter", "hold", "hold", "exit"]
    assert signals[1]["prior_high"] == pytest.approx(158.2)
    assert signals[-1]["ma_slow"] < prices[-1] < signals[-1]["trail"]
    assert signals[-1]["trail"] == signals[-2]["trail"] == signals[-3]["trail"]
    assert "止损" in signals[-1]["reason"]
    json.dumps(signals, allow_nan=False)


def test_steady_rise_and_cash_limit():
    prices = np.arange(100., 180.)
    bars = {"A": _bars(prices, width=3), "B": _bars(prices[::-1]), "C": _bars(prices % 2 + 100)}
    days = pd.DatetimeIndex(bars["A"].date)
    cfg = {"max_weight": 0.4}
    weights = swing_weights(bars, days, cfg)
    assert weights.iloc[-1].to_dict() == {"A": 0.4, "B": 0, "C": 0}
    rows = explain_swing(bars, days, cfg)
    assert [r["weight"] for r in rows] == weights.iloc[-1].tolist()
    assert "收盘新高" in explain_swing(bars, days[:60], cfg)[0]["reason"]
    many = {str(i): bars["A"] for i in range(9)}
    full = swing_weights(many, days, {})
    assert full.sum(axis=1).between(0, 1).all()
    np.testing.assert_allclose(full.iloc[-1], np.repeat(1/9, 9))


def test_future_rows_do_not_change_history():
    rng = np.random.default_rng(12)
    prices = np.cumsum(rng.normal(0.2, 0.5, 260)) + 100
    df = _bars(prices)
    days = pd.DatetimeIndex(df.date)
    long = swing_weights({"A": df}, days, {})
    for n in [41, 60, 131, 246]:
        short = {"A": df.iloc[:n]}
        pd.testing.assert_frame_equal(long.iloc[:n], swing_weights(short, days[:n], {}))
        assert explain_swing(short, days[:n], {}) == explain_swing({"A": df}, days[:n], {})


def test_stale_invalid_and_proxy_quotes_are_not_traded():
    df = _bars(np.arange(100., 200.))
    days = pd.DatetimeIndex(df.date)
    proxy = df.copy()
    proxy.attrs["is_proxy"] = True
    halted = df.assign(volume=1.)
    halted.loc[99, "volume"] = 0
    invalid = df.copy()
    invalid.loc[99, "high"] = 1
    bars = {"stale": df.iloc[:-1], "duplicate": pd.concat([df, df.tail(1)]),
            "invalid": invalid, "suspended": halted, "empty": pd.DataFrame(), "proxy": proxy}
    weights = swing_weights(bars, days, {})
    assert weights.iloc[-1].eq(0).all()
    assert weights.proxy.eq(0).all()
    rows = explain_swing(bars, days, {})
    assert all(r["state"] == "missing" for r in rows[:-1])
    assert rows[0]["last_bar"] == str(days[-2].date())
    assert rows[-1]["state"] == "proxy"
    json.dumps(rows, allow_nan=False)
    assert swing_weights({"gap": df.drop(index=84)}, days, {}).gap.iloc[84:].eq(0).all()


def test_invalid_knobs_and_dates_are_rejected():
    df = _bars(np.arange(100., 180.))
    days = pd.DatetimeIndex(df.date)
    for params in [{"max_weight": 1.5}, {"er_min": -1}, {"atr_mult": np.inf}, {"ma_gate": 20}]:
        with pytest.raises(ValueError):
            swing_weights({"A": df}, days, params)
    with pytest.raises(ValueError):
        swing_weights({"A": df}, days[::-1], {})
    assert swing_weights({}, days, {}).shape == (len(days), 0)
    assert explain_swing({"A": df}, days[:0], {}) == []
