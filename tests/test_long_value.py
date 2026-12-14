"""长期价值筛选。手算年报、估值与季度权重，验证历史决策对未来数据不敏感。"""
import numpy as np
import pandas as pd
import pytest

from strategy.long_value import screen, value_weights

PARAMS = dict(report_years=3, slots=2, min_roe=.10, min_cash_ratio=.8, max_pe=22, max_pb=4,
              stock_fraction=.5, dividend={"515180": "红利", "512890": "低波"},
              max_period_days=870, max_publication_days=460)
STOCK = {"600001": {"name": "甲", "sector": "消费"}}


def _annual(code="600001"):
    return pd.DataFrame({
        "code": code, "period": pd.to_datetime(["2021-12-31", "2022-12-31", "2023-12-31"]),
        "published": pd.to_datetime(["2022-03-29", "2023-03-29", "2024-03-29"]),
        "eps": [1., 2., 3.], "bps": [8., 9., 10.], "roe": [.11, .20, .12],
        "ocfps": [.2, 2., 3.], "source": "初报",
    })


def _screen(reports, price=30., day="2024-04-01", **changes):
    chosen, rows = screen(reports, {"600001": price}, STOCK, day, {**PARAMS, **changes})
    assert rows[0]["selected"] == bool(chosen)
    return rows[0]


def test_publication_and_correction_only_visible_after_disclosure_day():
    original = _annual()
    revision = original.tail(1).assign(published=pd.Timestamp("2024-05-08"), eps=-1., source="更正")
    versions = pd.concat([revision, original], ignore_index=True)
    assert not _screen(versions, day="2024-03-29 15:00")["selected"]
    assert _screen(versions, day="2024-04-01") == _screen(original)
    on_day = _screen(versions, day="2024-05-08")
    assert on_day["selected"] and on_day["source"] == "初报"
    later = _screen(versions, day="2024-05-09")
    assert not later["selected"] and later["source"] == "更正"


def test_same_day_conflicting_revisions_only_matter_when_visible():
    original = _annual()
    revision = original.tail(1).assign(published=pd.Timestamp("2024-05-08"), eps=-1.)
    reports = pd.concat([original, revision, revision.assign(eps=3.5)], ignore_index=True)
    assert _screen(reports) == _screen(original)
    with pytest.raises(ValueError):
        _screen(reports, day="2024-05-09")


def test_required_history_is_consecutive_and_fresh():
    data = _annual()
    assert not _screen(data.tail(2))["selected"]
    data.loc[0, "period"] = pd.Timestamp("2020-12-31")
    assert not _screen(data)["selected"]
    assert not _screen(_annual(), max_period_days=80)["selected"]
    assert not _screen(_annual(), max_publication_days=2)["selected"]


def test_empty_calendar_or_unavailable_data_produces_no_positions():
    days = pd.to_datetime(["2024-04-01", "2024-04-02"])
    blank = _annual().iloc[:0]
    weights, details, history = value_weights({}, days[:0], blank, STOCK, PARAMS)
    assert weights.empty and not history and not details
    weights, details, _ = value_weights({}, days, blank, STOCK, PARAMS)
    assert not details[0]["selected"] and (weights == 0).all().all()


def test_cash_conversion_uses_sums_and_roe_is_median():
    row = _screen(_annual())
    assert row["selected"]
    assert [row[k] for k in ("pe", "pb", "roe", "cash_ratio", "score")] == pytest.approx(
        [10., 3., .12, 5.2 / 6, .22])
    assert not _screen(_annual(), min_roe=.13)["selected"]
    assert not _screen(_annual(), 30., max_pe=9.)["selected"]
    assert not _screen(_annual(), min_cash_ratio=.87)["selected"]
    # 累计现金充足但最后一年为负，仍不可入选。
    assert not _screen(_annual().assign(ocfps=[8., 9., -1.]))["selected"]
    assert not _screen(_annual().assign(eps=[1., 0., 3.]))["selected"]
    assert not _screen(_annual().assign(bps=[8., 9., 0.]))["selected"]
    assert not _screen(_annual().assign(ocfps=[np.nan, 8., 9.]))["selected"]


@pytest.mark.parametrize("price", [0., -1., np.nan, np.inf, 41.])
def test_missing_or_expensive_price_fails_screen(price):
    assert not _screen(_annual(), price)["selected"]


def test_industry_limit_and_tied_incumbent():
    stocks = {**STOCK, "600002": {"name": "乙", "sector": "消费"},
              "600003": {"name": "丙", "sector": "能源"}}
    reports = pd.concat([_annual(code) for code in stocks], ignore_index=True)
    prices = {"600001": 30., "600002": 30., "600003": 36.}
    assert screen(reports, prices, stocks, "2024-04-01", PARAMS)[0] == ["600001", "600003"]
    chosen, details = screen(reports, prices, stocks, "2024-04-01", PARAMS, held=["600002"])
    assert chosen == ["600002", "600003"]
    assert {d["code"] for d in details if d["selected"]} == set(chosen)


def test_quarterly_decisions_use_raw_prices_and_do_not_backfill_revisions():
    days = pd.to_datetime(["2024-04-01", "2024-04-02", "2024-06-28", "2024-07-01", "2024-10-08"])
    stock = pd.DataFrame({"date": days, "raw_close": [30., 65., 20., 30., 30.], "close": 300.})
    fund = pd.DataFrame({"date": days, "raw_close": 2., "volume": 100.})
    bars = {"600001": stock, "515180": fund.iloc[:4], "512890": fund.iloc[:3]}
    original = _annual()
    revised = original.tail(1).assign(published=pd.Timestamp("2024-05-08"), eps=-1.)
    reports = pd.concat([original, revised], ignore_index=True)
    weights, _, history = value_weights(bars, days, reports, STOCK, PARAMS)
    expected = pd.DataFrame({"515180": [.375, .375, .375, 1., 0.],
                             "512890": [.375, .375, .375, 0., 0.],
                             "600001": [.25, .25, .25, 0., 0.]}, index=days)
    pd.testing.assert_frame_equal(weights, expected, check_like=True)
    assert [d["date"] for d in history] == ["2024-04-01", "2024-07-01", "2024-10-08"]
    before, _, prior = value_weights({c: df.iloc[:3] for c, df in bars.items()}, days[:3],
                                     original, STOCK, PARAMS)
    pd.testing.assert_frame_equal(before, weights.iloc[:3])
    assert prior == history[:1]


def test_invalid_or_suspended_quotes_do_not_create_value_allocations():
    days = pd.to_datetime(["2024-04-01", "2024-04-02"])
    suspended = pd.DataFrame({"date": days, "raw_close": 20., "volume": [0, 500]})
    bars = {"600001": suspended, "515180": suspended, "512890": suspended.assign(raw_close=np.inf)}
    weights, _, _ = value_weights(bars, days, _annual(), STOCK, PARAMS)
    assert (weights == 0).all().all()
