"""前瞻研究假设的计时、复权、同窗和拒判条件。"""
import json

import numpy as np
import pandas as pd
import pytest

from strategy.research_outcome import evaluate


DAYS = pd.bdate_range("2025-01-03", periods=70)
HYP = dict(code="000001", direction="outperform", horizon=5, created="2025-01-03T10:00:00+08:00")


def _prices(a, b):
    frame = pd.DataFrame({"date": DAYS, "open": a, "close": b, "volume": 100.})
    frame.attrs["basis"] = "hfq"
    return frame


def _bars():
    asset = _prices(100., 110.)
    asset.loc[0, ["open", "close"]] = 999.  # 假设形成当日不可参与收益
    asset["raw_close"] = asset.close / 2
    asset.loc[1, "close"] = 115.
    asset.loc[6, "close"] = 75.
    return {"000001": asset, "510300": _prices(10., 10.2)}


@pytest.mark.parametrize("horizon", [5, 20, 60])
def test_exact_n_sessions_from_next_open(horizon):
    hyp = dict(HYP, horizon=horizon)
    bars = _bars()
    early = evaluate(hyp, bars, str(DAYS[horizon - 1].date()))
    assert early["status"] == "pending" and early["remaining"] == 1 and "hit" not in early
    outcome = evaluate(hyp, bars, str(DAYS[horizon].date()))
    assert outcome["status"] == "evaluated"
    assert outcome["start"] == "2025-01-06" and outcome["end"] == str(DAYS[horizon].date())
    assert outcome["hit"] is True and outcome["elapsed"] == horizon
    assert [outcome[k] for k in ("asset_return", "benchmark_return", "excess")] == pytest.approx([.10, .02, .08])
    assert outcome == evaluate(hyp, bars, str(DAYS[-1].date()))
    assert outcome == evaluate(hyp, {c: d.iloc[:horizon+1] for c, d in bars.items()}, str(DAYS[horizon].date()))
    json.dumps(outcome, allow_nan=False)


def test_late_timestamp_and_underperformance():
    # 周日 UTC 17 点已是北京时间周一，观察从周二开始。
    hyp = dict(HYP, created="2025-01-05T17:00:00Z", direction="underperform")
    bars = _bars()
    assert evaluate(hyp, bars, "2025-01-06")["elapsed"] == 0
    row = evaluate(hyp, bars, "2025-01-13")
    assert row["start"] == "2025-01-07" and row["end"] == "2025-01-13"
    assert row["hit"] is True and row["excess"] == pytest.approx(-.27)


def test_no_evaluation_for_partial_or_future_data():
    bars = _bars()
    early = evaluate(HYP, bars, "2025-01-07")
    assert early["elapsed"] == 2 and early["status"] == "pending"
    for df in bars.values():
        df.loc[3:, ["close", "open", "volume"]] = 0
    assert evaluate(HYP, bars, "2025-01-07") == early
    for day in ["2025-01-02", "2025-01-03", "2025-01-05"]:
        row = evaluate(HYP, bars, day)
        assert row["status"] == "pending" and row["elapsed"] == 0 and "hit" not in row


@pytest.mark.parametrize("codes", [["510300"], ["000001"], ["000001", "510300"]])
def test_gap_detected_even_when_asset_and_benchmark_both_missing(codes):
    bars = _bars()
    bars["515180"] = _prices(1., 1.)
    for c in codes:
        bars[c] = bars[c].drop(index=3)
    row = evaluate(HYP, bars, "2025-02-01")
    assert row["status"] == "unavailable" and "2025-01-08" in row["reason"]
    assert "hit" not in row


@pytest.mark.parametrize("field,bad", [("open", 0.), ("close", np.nan), ("volume", 0.), ("close", np.inf)])
def test_reject_bad_or_suspended_bar(field, bad):
    bars = _bars()
    bars["000001"].loc[3, field] = bad
    row = evaluate(HYP, bars, "2025-02-01")
    assert row["status"] == "unavailable" and "hit" not in row
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("changed", [{"benchmark": "000001"}, {"created": None}, {"direction": "buy"},
                                      {"horizon": 10}, {"horizon": "5"}, {"code": "000002"}])
def test_reject_ambiguous_hypothesis(changed):
    row = evaluate({**HYP, **changed}, _bars(), "2025-01-30")
    assert row["status"] == "unavailable" and row["reason"]


def test_equal_return_and_untrusted_sources():
    bars = _bars()
    bars["000001"] = bars["510300"].copy()
    for direction in ("outperform", "underperform"):
        assert evaluate(dict(HYP, direction=direction), bars, "2025-02-01")["hit"] is False
    for attrs in ({"basis": "unknown"}, {"basis": "hfq", "is_proxy": True}):
        bars["000001"].attrs = attrs
        assert evaluate(HYP, bars, "2025-02-01")["status"] == "unavailable"
    bars["000001"] = pd.concat([bars["510300"], bars["510300"].iloc[[4]]])
    assert evaluate(HYP, bars, "2025-02-01")["status"] == "unavailable"
