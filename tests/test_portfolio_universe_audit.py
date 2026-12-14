"""更换股票池只影响当季排名、目标持仓及由此产生的交易与损益。"""
import json

import numpy as np
import pandas as pd
import pytest

from agent.portfolio import settings
from backtest.portfolio import performance, simulate
from strategy.long_value import value_weights
from strategy.portfolio_universe_audit import audit_universe


@pytest.fixture
def sample(tmp_path):
    watch = tmp_path / "watch.yaml"
    watch.write_text('stocks: [{code: "000001"}, {code: "000003"}]', encoding="utf-8")
    cfg = settings()
    cfg["value"].update(watchlist=str(watch), dividend={"515180": "红利"}, slots=2)
    cfg["iteration"]["min_oos_years"] = 1
    stocks = {c: {"name": c, "sector": s} for c, s in
              [("000001", "甲"), ("000002", "甲"), ("000003", "乙")]}
    dates = pd.bdate_range("2020-01-02", "2022-02-01")
    rates = {"000001": .0004, "000002": -.0001, "000003": .0003, "515180": .0002, "159915": .0009}
    bars = {}
    for code, rate in rates.items():
        values = 10 * np.exp(np.arange(len(dates)) * rate)
        bars[code] = pd.DataFrame(dict(date=dates, open=values, close=values,
                                       raw_open=values, raw_close=values, volume=1000.))
    reports = pd.DataFrame([dict(code=c, period=pd.Timestamp(y, 12, 31), published=pd.Timestamp(y + 1, 3, 31),
                                 eps=2., bps=6., roe=.25 if c == "000002" else .18, ocfps=2., source="年报")
                            for c in stocks for y in range(2016, 2022)])
    swing = pd.DataFrame({"159915": np.where(dates.month % 2, .5, 0.)}, index=dates)
    return cfg, bars, reports, stocks, dates, swing, pd.Timestamp("2021-01-04")


def test_scored_once_matches_independent_reselection_and_cash_account(sample):
    cfg, bars, reports, stocks, dates, tactical, start = sample
    audit = audit_universe(*sample)
    json.dumps(audit, allow_nan=False)
    assert [r["kind"] for r in audit["rows"]] == ["all", "watchlist", "extension", "exclude", "exclude"]
    assert {r["sector"] for r in audit["rows"][-2:]} == {"甲", "乙"}
    subsets = {"all": stocks, "watchlist": ["000001", "000003"], "extension": ["000002"],
               "甲": ["000003"], "乙": ["000001", "000002"]}
    for row in audit["rows"]:
        subset = {c: stocks[c] for c in subsets[row["sector"] or row["kind"]]}
        core, _, _ = value_weights(bars, dates, reports, subset, cfg["value"])
        expected = pd.concat([core * .60, tactical * .40], axis=1)
        path, fills = simulate(bars, expected, subset, cfg["capital"], cfg["costs"],
                               etf_limits=cfg["etf_open_limits"])
        stats = performance(path, start)
        assert stats == {k: row[k] for k in stats}
        assert row["stock_trades"] == ((fills.date >= start) & fills.code.isin(subset)).sum()
        assert row["stock_exposure"] and row["pool_size"] == len(subset)
    # 自选股同业备选替补行业扩充股，结果不同于只把未入池的资金留空。
    assert audit["rows"][1]["cagr"] > audit["rows"][0]["cagr"]


def test_no_stock_fills_cannot_validate_value_selection(sample):
    cfg, _, reports, *_ = sample
    reports.loc[reports.code == "000002", "eps"] = -1.
    cfg.update(target_cagr=.001, max_drawdown=.99)
    row = audit_universe(*sample)["rows"][2]
    assert row["cagr"] > cfg["target_cagr"] and row["trades"] > 0
    assert row["stock_trades"] == 0 and not row["stock_exposure"]
    assert row["passed"] is None and "未形成个股仓" in row["note"]


def test_carried_position_is_distinct_from_an_empty_stock_sleeve(sample):
    cfg, bars, *_ = sample
    cfg["costs"].update(commission=0., minimum=0., slippage=0., sell_tax=0.)
    for frame in bars.values():
        frame[["open", "close", "raw_open", "raw_close"]] = 10.
    row = audit_universe(*sample)["rows"][2]
    assert row["stock_trades"] == 0 and row["stock_exposure"]
    assert row["passed"] is None and "期初" in row["note"]


def test_missing_short_or_misaligned_validation_period(sample):
    *inputs, tactical, start = sample
    assert not audit_universe(*inputs, tactical, None)["rows"]
    short = audit_universe(*inputs, tactical, tactical.index[-10])
    assert all(r["passed"] is None and "年数不足" in r["note"] for r in short["rows"])
    with pytest.raises(ValueError, match="交易日历"):
        audit_universe(*inputs, tactical.iloc[1:], start)
