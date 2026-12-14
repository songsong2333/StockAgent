"""组合研究端到端回归。四条合成日线代表基准、红利、波段与个股。"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from agent.portfolio import choose, research, settings, walk_forward


@pytest.fixture
def sample():
    cfg = deepcopy(settings())
    cfg.update(start="2020-01-02", target_cagr=.10, max_drawdown=.15, benchmark="510300")
    cfg["value"].update(dividend={"515180": "红利"}, slots=1, stock_fraction=.5)
    cfg["swing"].update(etfs={"159915": "波段"}, max_weight=.95)
    cfg["iteration"].update(train_years=1, min_oos_years=1, min_improvement=.01, baseline="固定",
                            profiles={"固定": {"value": .75, "swing": .25},
                                      "候选": {"value": .25, "swing": .75}})
    stocks = {"000001": {"name": "样本", "sector": "A"}}
    dates = pd.bdate_range("2019-09-02", "2023-06-30")
    bars = {}
    for code, rate in {"510300": .0002, "515180": .0006, "159915": .0015, "000001": .0004}.items():
        px = 10 * np.exp(np.arange(len(dates)) * rate)
        df = pd.DataFrame(dict(date=dates, open=px, high=px * 1.0005, low=px * .9995,
                               close=px, raw_close=px, raw_open=px, volume=10000.))
        df.attrs["basis"] = "hfq"
        bars[code] = df
    reports = pd.DataFrame([
        dict(code="000001", period=pd.Timestamp(y, 12, 31), published=pd.Timestamp(y + 1, 3, 31),
             eps=1.5, bps=8., roe=.15, ocfps=1.8, source="test") for y in range(2016, 2023)
    ])
    return cfg, bars, reports, stocks


def test_fixed_targets_candidate_and_stressed_replay(sample):
    report, daily, fills, main, trial_fills, trial = research(*sample, "2023-06-30")
    metrics = report["metrics"]
    assert not report["problems"] and report["profile"] == "候选"
    assert main["159915"].iloc[-1] == pytest.approx(.25 * .95)
    assert trial["159915"].iloc[-1] == pytest.approx(.75 * .95)
    allocations = {r["code"]: r["weight"] for r in report["allocations"]}
    assert allocations["159915"] == main["159915"].iloc[-1]
    assert sum(allocations.values()) == pytest.approx(1.)

    # 决策日收盘只产生目标。样本外从下一交易日开始，净值以决策日收盘为锚。
    signal = pd.Timestamp(report["decisions"][0]["date"])
    start = daily.index[daily.index.get_loc(signal) + 1]
    assert trial_fills.loc[trial_fills.signal_date == signal, "date"].min() == start
    for key, equity, trades in [("baseline", daily.equity, fills), ("oos", daily.adaptive_equity, trial_fills)]:
        m = metrics[key]
        assert m["start"] == str(start.date())
        assert m["total_return"] == pytest.approx(equity.iloc[-1] / equity.loc[signal] - 1)
        assert m["fees"] == pytest.approx(trades.loc[trades.date >= start, "cost"].sum())
        assert metrics["stress_" + key]["fees"] > m["fees"] > 0
        assert metrics["stress_" + key]["cagr"] < m["cagr"]
        assert metrics["open_" + key] == m  # 没有开盘跳空
    for yearly, key in [("baseline", "baseline"), ("adaptive", "oos"), ("benchmark", "benchmark")]:
        growth = np.prod([1 + y[yearly] for y in report["annual"]])
        assert growth == pytest.approx(1 + metrics[key]["total_return"])
    assert metrics["oos"]["cagr"] > metrics["baseline"]["cagr"]
    assert metrics["oos"]["max_dd"] < metrics["baseline"]["max_dd"]
    assert not report["experiment"]["eligible"]  # 高收益不能抵消回撤恶化

    # 只移动考核门槛到正常和双倍费用之间，不能据此改变历史决策或交易。
    sample[0]["target_cagr"] = (metrics["oos"]["cagr"] + metrics["stress_oos"]["cagr"]) / 2
    strict = research(*sample, "2023-06-30")[0]
    assert strict["decisions"] == report["decisions"] and strict["metrics"] == metrics
    assert "双倍成本" in strict["experiment"]["decision"]


def test_future_prices_and_restatements_leave_prior_results_intact(sample):
    cfg, bars, reports, stocks = sample
    cutoff = pd.Timestamp("2022-06-30")
    past = research(*sample, cutoff)
    # 期后才发布的更正，即使报告期早于截止日也不能提前看到。
    revision = reports.loc[reports.period.dt.year == 2021].assign(
        published=pd.Timestamp("2022-07-01"), eps=-2.)
    revised = pd.concat([reports, revision], ignore_index=True)
    swing = bars["159915"]
    swing.loc[swing.date > cutoff, ["open", "close", "high", "low", "raw_open", "raw_close"]] *= .65
    replay = research(cfg, bars, revised, stocks, cutoff)
    assert replay[0] == past[0]
    future = research(cfg, bars, revised, stocks, "2023-06-30")
    assert [d for d in future[0]["decisions"] if pd.Timestamp(d["date"]) <= cutoff] == past[0]["decisions"]
    for i in (1, 3, 5):  # 每日净值和两套目标
        pd.testing.assert_frame_equal(future[i].loc[:cutoff], past[i])
    for i in (2, 4):
        pd.testing.assert_frame_equal(future[i].loc[future[i].date <= cutoff], past[i])
    assert future[3].at["2022-07-01", "000001"] > 0  # 公告当日仍不可见
    assert future[3].at["2022-10-03", "000001"] == 0


def test_annual_training_excludes_decision_day(sample):
    cfg = sample[0]
    dates = pd.bdate_range("2020-01-02", "2022-02-01")
    fixed = pd.DataFrame(dict(equity=100., fees=0., trades=0, amount=0., blocked=0), index=dates)
    trial = fixed.assign(equity=np.linspace(100, 200, len(dates)))
    # 第一次选优当天突然下跌，只有下一次年度复核才能用到这次下跌。
    trial.loc["2021-01-01":, "equity"] *= .5
    active, decisions = walk_forward({"固定": fixed, "候选": trial}, cfg)
    assert [(d["train_start"], d["train_end"], d["date"], d["profile"]) for d in decisions] == [
        ("2020-01-02", "2020-12-31", "2021-01-01", "候选"),
        ("2021-01-01", "2021-12-31", "2022-01-03", "固定"),
    ]
    assert active.loc["2020"].eq("固定").all() and active.loc["2021"].eq("候选").all()
    assert active.loc["2022"].eq("固定").all()


@pytest.mark.parametrize("end, problem", [
    ("2020-12-31", "样本外区间不足"), ("2021-06-30", "样本外区间不足"), ("2023-07-05", "基准行情"),
])
def test_quality_blocks_even_favorable_history(sample, end, problem):
    report = research(*sample, end)[0]
    assert report["metrics"]["full"]["cagr"] > report["target_cagr"]
    assert any(problem in item for item in report["problems"])
    assert "证据不足" in report["verdict"] and "证据不足" in report["experiment"]["verdict"]
    assert not report["allocations"] and not report["experiment"]["eligible"]


@pytest.mark.parametrize("metadata", [{"basis": "raw"}, {"is_proxy": True}, {"basis": None}])
def test_reject_unadjusted_or_proxy_prices(sample, metadata):
    sample[1]["159915"].attrs.update(metadata)
    with pytest.raises(ValueError, match="159915"):
        research(*sample, "2023-06-30")


def test_choose_respects_drawdown_and_minimum_gain():
    scores = {"当前": {"cagr": .12, "max_dd": -.15}, "进取": {"cagr": .25, "max_dd": -.16},
              "稳健": {"cagr": .125, "max_dd": -.08}}
    assert choose(scores, "当前", .15, .01)[0] == "当前"
    assert choose(scores, "当前", .15, .003)[0] == "稳健"
    assert choose(scores, "进取", .15, .01)[0] == "稳健"
    assert choose(scores, "当前", .05, .01)[0] == "稳健"


def test_audit_reproduces_main_and_does_not_change_decisions(sample, tmp_path):
    from agent.portfolio import save_run
    import json
    cfg, bars, reports, stocks = sample
    # 审计只从本次样本中区分自选和扩充池。
    watch = tmp_path / "watch.yaml"
    watch.write_text("stocks: [{code: '000001'}]\n", encoding="utf-8")
    cfg["value"]["watchlist"] = str(watch)
    old = research(*sample, "2023-06-30")[0]
    result = research(*sample, "2023-06-30", audit=True)
    report = result[0]
    assert {k: v for k, v in report.items() if k != "audit"} == old
    info = report["audit"]
    assert info["pools"]["rows"][0]["cagr"] == report["metrics"]["baseline"]["cagr"]
    assert len(info["windows"]["baseline"]["summary"]) == 1
    out = save_run(tmp_path, result, publish=False)
    assert not (tmp_path / "latest.json").exists()
    assert len(pd.read_csv(out / "pools.csv")) == len(info["pools"]["rows"])
    assert len(pd.read_csv(out / "windows.csv")) == sum(len(s["rows"]) for s in info["windows"].values())
    assert json.loads((out / "report.json").read_text())["audit"] == info


def test_ambiguous_etf_volume_blocks_publishable_weights(sample):
    prices = sample[1]["159915"]
    prices.loc[prices.date == "2022-05-03", "volume"] = 0
    report = research(*sample, "2023-06-30", audit=True)[0]
    assert any("成交量为零" in p for p in report["problems"])
    assert not report["allocations"] and not report.get("audit")


@pytest.mark.parametrize("missing,problem", [
    ("2023-06-30", "晚于基准末日 2023-06-29"),
    ("2022-05-03", "共同交易日 1 天（2022-05-03）"),
])
def test_benchmark_omitted_session_blocks_evidence(sample, missing, problem):
    cfg, bars, _, _ = sample
    benchmark = bars[cfg["benchmark"]]
    bars[cfg["benchmark"]] = benchmark.loc[benchmark.date != missing]
    # 即使请求日在周末、基准仅落后一天，其他标的的更新也不能被截掉后继续判达标。
    report = research(*sample, "2023-07-02", audit=True)[0]
    assert any(problem in item for item in report["problems"])
    assert not report["allocations"] and not report.get("audit")
    assert not report["experiment"]["eligible"]


def test_calendar_check_uses_market_evidence_not_weekdays_or_suspensions(sample):
    from agent.portfolio import _quality

    cfg, bars, reports, stocks = sample
    day = pd.Timestamp("2022-05-03")
    for code, frame in bars.items():
        if code in {cfg["benchmark"], "159915"}:
            bars[code] = frame.loc[(frame.date != day) & (frame.date >= "2020-01-02")]
        elif code == "515180":
            frame.loc[frame.date == day, "volume"] = 0.
            frame.loc[frame.date == day, ["high", "low"]] = frame.loc[frame.date == day, "close"].iloc[0]
        else:
            # 同一只股票两条重复记录不构成两个独立标的。
            bars[code] = pd.concat([frame, frame.loc[frame.date == day]])
    cal = pd.DatetimeIndex(bars[cfg["benchmark"]].date)
    assert not _quality(cfg, bars, reports, stocks, cal, pd.Timestamp("2023-07-02"))


def test_cash_audit_can_only_compare_visible_and_matching_annual_vintages(sample):
    from strategy.long_value import allocate_value, quarterly_scores
    from strategy.value_cash_audit import audit_cash
    from strategy.right_side import swing_weights

    cfg, bars, reports, stocks = sample
    calendar = pd.DatetimeIndex(bars[cfg["benchmark"]].date)
    dates = calendar[calendar >= cfg["start"]]
    start = pd.Timestamp("2021-01-04")
    tactical = swing_weights({"159915": bars["159915"]}, calendar, cfg["swing"]).loc[dates]
    scores = quarterly_scores(bars, dates, reports, stocks, cfg["value"])
    weights, _, selections = allocate_value(dates, scores, stocks, cfg["value"])
    fixed = pd.concat([weights * .75, tactical * .25], axis=1)
    totals = reports[["code", "period", "published"]].assign(
        operating_cash=180., net_profit=150., parent_profit=130.)

    def compare(data):
        return audit_cash(cfg, bars, stocks, dates, tactical, start, scores, selections, data, fixed)

    equal = compare(totals)
    assert equal["covered"] == equal["tested"] > 0
    assert not equal["changes"]
    for key in ["cagr", "max_dd", "fees", "fresh_cagr"]:
        assert len({r[key] for r in equal["rows"]}) == 1

    # 公告日当天仍沿用旧报告，下一季才可使用较低的新现金流。
    reduced = totals.copy()
    reduced.loc[reduced.period.dt.year >= 2021, "operating_cash"] = 1.
    changed = compare(reduced)
    assert changed["coverage_changes"] == 0 and changed["method_changes"] > 0
    assert all(row["date"] > "2022-03-31" for row in changed["changes"])
    assert changed["changes"][0]["method_out"] == ["000001"]

    # 可以标出数据覆盖的损失，但不能把缺少个股仓的收益计为通过。
    old = compare(totals.head(1))
    assert old["covered"] == 0 and old["coverage_changes"] > 0 and old["method_changes"] == 0
    assert old["rows"][1]["passed"] is None and old["rows"][2]["passed"] is None
