"""留档只接受首次模型目标，历史回放不补填前瞻交易。"""
import json

import pandas as pd
import pytest

from agent import portfolio, tools
from agent.portfolio_tracking import observe
from backtest.portfolio import simulate


def _fixture():
    costs = dict(commission=0, minimum=0, slippage=0, sell_tax=0, lot=100)
    cfg = dict(capital=10000, costs=costs, etf_open_limits={"518880": .095})
    days = pd.bdate_range("2026-01-16", periods=5)
    price = [10., 10., 11., 10., 10.]
    bars = {"518880": pd.DataFrame(dict(date=days, open=price, close=price, raw_open=price, raw_close=price))}
    return cfg, bars, days


def _result(days, weight, problems=()):
    targets = pd.DataFrame({"518880": weight}, index=days)
    return ({"as_of": str(days[-1].date()), "problems": problems}, None, None, targets, None, targets.copy())


def test_record_once_and_measure_only_subsequent_trades(tmp_path):
    cfg, bars, days = _fixture()
    first = observe(tmp_path, cfg, bars, {}, _result(days[:1], 1.), "2026-01-18 18:00")
    assert first["sessions"] == 0 and first["observations"] == 1
    changed = observe(tmp_path, cfg, bars, {}, _result(days[:1], 0.), "2026-01-18 19:00")
    assert changed["conflict"]
    later = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 18:00")
    assert later["observations"] == 2 and later["sessions"] == 2
    assert later["baseline"]["total_return"] == pytest.approx(.10)
    assert later["baseline"]["cagr"] is None
    assert later["baseline"]["trades"] == 1
    assert len(list(tmp_path.rglob("*.json"))) == 2
    # 修改本金会生成独立记录，新版本不能继承旧收益。
    cfg["capital"] *= 2
    new = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 18:00")
    assert new["version"] != first["version"] and new["sessions"] == 0


def test_late_data_never_backdates_orders(tmp_path):
    cfg, bars, days = _fixture()
    observe(tmp_path, cfg, bars, {}, _result(days[:1], 1.), "2026-01-20 14:00")
    paused = observe(tmp_path, cfg, bars, {}, _result(days[:4], 0., ["缺行情"]), "2026-01-21 17:00")
    assert paused["observations"] == 1 and paused["locked_through"] is None and paused["pending_reason"]
    result = observe(tmp_path, cfg, bars, {}, _result(days[:4], 0.), "2026-01-21 17:05")
    assert result["observations"] == 2 and result["start"] == "2026-01-20"
    assert result["baseline"]["trades"] == 1
    assert result["baseline"]["total_return"] == 0.


@pytest.mark.parametrize("arrival,expected_turnover", [
    ("2026-04-01 16:00", .70),  # 4月2日开盘卖 100 股，20 元
    ("2026-04-02 14:00", .68),  # 晚到，推迟至 4月3日开盘，18 元
    (None, .50),                 # 季度首日缺少记录，不允许按历史信号补交易
])
def test_quarterly_signal_rebalances_unchanged_weights_only_when_recorded(
        tmp_path, arrival, expected_turnover):
    cfg, bars, _ = _fixture()
    days = pd.bdate_range("2026-03-30", periods=5)
    frame = bars["518880"]
    frame["date"] = days
    frame["open"] = frame["raw_open"] = [10., 10., 10., 20., 18.]
    frame["close"] = frame["raw_close"] = [10., 10., 20., 18., 18.]
    observe(tmp_path, cfg, bars, {}, _result(days[:1], .5), "2026-03-30 17:00")
    if arrival:
        observe(tmp_path, cfg, bars, {}, _result(days[:3], .5), arrival)
    report = observe(tmp_path, cfg, bars, {}, _result(days, .5), "2026-04-03 17:00")
    assert report["baseline"]["turnover"] == pytest.approx(expected_turnover)
    assert report["adaptive"] == report["baseline"]
    if arrival == "2026-04-01 16:00":
        ledger, _ = simulate(bars, _result(days, .5)[3], {}, cfg["capital"], cfg["costs"])
        assert report["baseline"]["total_return"] == pytest.approx(ledger.equity.iloc[-1] / 10000 - 1)


def test_late_record_timestamp_uses_shanghai_time(tmp_path):
    cfg, bars, days = _fixture()
    # UTC 周日 18 点已经是北京时间周一，不能以周一开盘价成交。
    observe(tmp_path, cfg, bars, {}, _result(days[:1], 1.), "2026-01-18 18:00:00Z")
    report = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 16:00")
    assert report["start"] == "2026-01-19"
    assert report["baseline"]["trades"] == 0 and report["baseline"]["blocked"] == 1


def test_invalid_first_record_cannot_lock_out_valid_target(tmp_path):
    cfg, bars, days = _fixture()
    with pytest.raises(ValueError, match="16 点"):
        observe(tmp_path, cfg, bars, {}, _result(days, 1.), "2026-01-22 15:59")
    with pytest.raises(ValueError, match="权重"):
        observe(tmp_path, cfg, bars, {}, _result(days, 1.1), "2026-01-22 16:00")
    assert not list(tmp_path.rglob("*.json"))
    result = observe(tmp_path, cfg, bars, {}, _result(days, .5), "2026-01-22 16:00")
    assert result["observations"] == 1 and not result["conflict"]


def test_etf_near_limit_exit_retries_but_open_sensitivity_fills():
    cfg, bars, days = _fixture()
    weights = pd.DataFrame({"518880": [1., 1., 0., 0., 0.]}, index=days)
    frame = bars["518880"]
    frame.loc[3, ["open", "close", "raw_open", "raw_close"]] = 9.90
    limited, order = simulate(bars, weights, {}, 10000, cfg["costs"], etf_limits=cfg["etf_open_limits"])
    regular, _ = simulate(bars, weights, {}, 10000, cfg["costs"])
    assert order.date.iloc[-1] == days[4] and limited.blocked.sum() == 1
    assert limited.equity.iloc[-1] == 10000 and regular.equity.iloc[-1] == 9900


def test_refuse_mutating_replay_or_no_save(tmp_path):
    for opts in ({"as_of": "2025-01-01"}, {"save": False}):
        with pytest.raises(ValueError, match="--refresh"):
            portfolio.run({"directory": str(tmp_path)}, update=True, **opts)
    assert not list(tmp_path.iterdir())


def test_chat_hides_stale_targets(monkeypatch):
    report = {"as_of": "2000-01-01", "warnings": [], "allocations": [{"code": "518880"}]}
    monkeypatch.setattr(portfolio, "latest_report", lambda: report)
    stale = json.loads(tools.dispatch({}, "portfolio_review", {}))
    assert "allocations" not in stale and stale["warning"]
    report.update(as_of=str(pd.Timestamp.now(tz="Asia/Shanghai").date()), swing=[{"code": "518880"}], value=[])
    fresh = json.loads(tools.dispatch({}, "portfolio_review", {"code": "518880"}))
    assert fresh["allocations"] and fresh["evidence"] == report["swing"]


def test_after_close_respects_weekends_holidays_and_calendar_range(monkeypatch):
    from scripts.run_portfolio import after_close
    from collector import aux_collector
    monkeypatch.setattr(aux_collector, "get_trade_dates", lambda **kw: ["2026-01-05", "2026-01-07"])
    assert not after_close(pd.Timestamp("2026-01-03 16:30"))
    assert not after_close(pd.Timestamp("2026-01-06 16:30"))
    assert after_close(pd.Timestamp("2026-01-07 16:30"))
    with pytest.raises(ValueError, match="日历"):
        after_close(pd.Timestamp("2026-01-08 16:30"))
    with pytest.raises(ValueError, match="完整日线"):
        after_close(pd.Timestamp("2026-01-07 13:00"))


def test_revised_history_never_rewrites_earlier_fills_or_equity(tmp_path):
    from agent.portfolio_ledger import export_ledger
    cfg, bars, days = _fixture()
    observe(tmp_path, cfg, bars, {}, _result(days[:1], 1.), "2026-01-18 18:00")
    report = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 17:00")
    assert report["accounts"]["baseline"]["equity"] == 11000.
    assert report["locked_sessions"] == 2 and report["accounts"]["baseline"]["pending"] == ["518880"]
    folder = tmp_path / "export"
    folder.mkdir()
    export_ledger(tmp_path, folder, report)
    originals = {f.name: f.read_bytes() for f in folder.glob("*.csv")}

    # 供应商修订了建仓当日和已结算的最后一天。冻结旧成交、挂单和前收。
    bars["518880"].loc[1:2, ["open", "close", "raw_open", "raw_close"]] = 25.
    repeat = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 17:05")
    assert repeat["revisions"] == ["2026-01-19", "2026-01-20"]
    assert repeat["baseline"] == report["baseline"]
    export_ledger(tmp_path, folder, repeat)
    assert {f.name: f.read_bytes() for f in folder.glob("*.csv")} == originals

    resumed = observe(tmp_path, cfg, bars, {}, _result(days[:4], 0.), "2026-01-21 17:00")
    assert resumed["accounts"]["baseline"]["cash"] == 10000.
    assert resumed["accounts"]["baseline"]["last_fills"][0]["side"] == "sell"
    assert resumed["baseline"]["max_dd"] == pytest.approx(-1/11)
    export_ledger(tmp_path, folder, resumed)
    fills = pd.read_csv(folder / "forward_trades.csv")
    assert fills[fills.strategy == "baseline"].date.tolist() == ["2026-01-19", "2026-01-21"]


def test_no_new_settlement_for_incomplete_data_or_changed_historical_calendar(tmp_path):
    cfg, bars, days = _fixture()
    first = observe(tmp_path, cfg, bars, {}, _result(days[:1], .5), "2026-01-16 17:00")
    assert "baseline" not in first and first["locked_sessions"] == 0
    partial = observe(tmp_path, cfg, bars, {}, _result(days[:2], 1., ["基准日历缺失"]), "2026-01-19 17:00")
    assert partial["locked_through"] == first["locked_through"]
    assert partial["pending_reason"] and partial["observations"] == 1
    next_report = observe(tmp_path, cfg, bars, {}, _result(days[:3], 0.), "2026-01-20 17:00")
    assert next_report["locked_sessions"] == 2 and next_report["baseline"]["trades"] == 1
    with pytest.raises(ValueError, match="日历"):
        observe(tmp_path, cfg, bars, {}, _result(days[[0, 2]], 0.), "2026-01-20 17:05")
    with pytest.raises(ValueError, match="回退"):
        observe(tmp_path, cfg, bars, {}, _result(days[:2], 0.), "2026-01-20 17:06")


def test_signal_change_after_settlement_detected(tmp_path):
    cfg, bars, days = _fixture()
    observe(tmp_path, cfg, bars, {}, _result(days[:1], .5), "2026-01-16 17:00")
    observe(tmp_path, cfg, bars, {}, _result(days[:2], .5), "2026-01-19 17:00")
    path = next(tmp_path.rglob("2026-01-16.json"))
    data = json.loads(path.read_text())
    data["adaptive"]["518880"] = .9
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="留档信号"):
        observe(tmp_path, cfg, bars, {}, _result(days[:2], .5), "2026-01-19 17:05")


def test_both_accounts_settle_in_one_transaction(tmp_path, monkeypatch):
    from agent import portfolio_ledger as pl
    cfg, bars, days = _fixture()
    observe(tmp_path, cfg, bars, {}, _result(days[:1], .5), "2026-01-16 17:00")
    original = pl.settle
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("候选账户结算中断")
        return original(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(pl, "settle", interrupted)
        with pytest.raises(ValueError, match="结算中断"):
            observe(tmp_path, cfg, bars, {}, _result(days[:2], .5), "2026-01-19 17:00")
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(next(tmp_path.rglob("ledger.sqlite3")))) as db:
        assert db.execute("SELECT day FROM ledger").fetchall() == [("2026-01-16",)]
    recovered = observe(tmp_path, cfg, bars, {}, _result(days[:2], .5), "2026-01-19 17:10")
    assert recovered["baseline"] == recovered["adaptive"]
    assert recovered["locked_sessions"] == 1 and recovered["baseline"]["trades"] == 1


def test_latest_report_marks_old_config_without_changing_snapshot(tmp_path, monkeypatch):
    from agent.portfolio_tracking import tracking_version
    cfg = {"directory": str(tmp_path), "capital": 10000}
    stocks = {"600001": {"name": "甲"}}
    monkeypatch.setattr(portfolio, "settings", lambda _: cfg)
    monkeypatch.setattr(portfolio, "universe", lambda _: (stocks, []))
    published = {"forward": {"version": tracking_version(cfg, stocks)}, "allocations": [{"weight": 1.}],
                 "warnings": [], "problems": []}
    path = tmp_path / "latest.json"
    path.write_text(json.dumps(published))
    assert portfolio.latest_report()["allocations"]
    stocks["600002"] = {"name": "乙"}
    report = portfolio.latest_report()
    assert not report["allocations"] and report["problems"]
    assert json.loads(path.read_text()) == published


def test_annual_forward_verdict_uses_locked_results_and_flags_missing_signals():
    from agent.portfolio_tracking import review_forward
    cfg = dict(max_drawdown=.15, target_cagr=.1, value={"dividend": {"515180": "红利"}},
               swing={"etfs": {"159915": "波段"}})
    metrics = dict(full_year=True, cagr=.10, max_dd=-.15, traded_codes=["000001", "515180", "159915"])
    summary = {"baseline": metrics, "adaptive": dict(metrics, cagr=.0999), "carried_sessions": 0}

    def verdict():
        return review_forward(summary, cfg, {"000001": {}})
    assert "通过" in verdict()["baseline"] and "未达" in verdict()["adaptive"]
    summary["carried_sessions"] = 1
    assert "未留档" in verdict()["baseline"]
    summary["carried_sessions"] = 0
    metrics.update(traded_codes=["000001", "515180"])
    assert "缺少" in verdict()["baseline"]
    metrics.update(full_year=False, cagr=None)
    assert "未满" in verdict()["baseline"]
    metrics.update(max_dd=-.151)
    assert "超过" in verdict()["baseline"]
    summary["conflict"] = True
    assert "核对" in verdict()["baseline"]


def test_full_year_anniversary_and_missing_signal_coverage(tmp_path):
    cfg, bars, _ = _fixture()
    dates = pd.bdate_range("2025-01-02", "2026-01-02")
    bars["518880"] = pd.DataFrame(dict(date=dates, raw_open=10., raw_close=10., open=10., close=10.))
    observe(tmp_path, cfg, bars, {}, _result(dates[:1], .50), "2025-01-02 17:00")
    before = observe(tmp_path, cfg, bars, {}, _result(dates[:-1], .5), "2026-01-01 17:00")
    assert before["baseline"]["cagr"] is None
    after = observe(tmp_path, cfg, bars, {}, _result(dates, .5), "2026-01-02 17:00")
    assert after["baseline"]["cagr"] == 0 and after["baseline"]["full_year"]
    assert after["carried_sessions"] == len(dates) - 3
