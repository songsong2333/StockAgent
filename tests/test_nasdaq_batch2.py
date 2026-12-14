"""批次2：真实成交、手工核验、未决占用与市值硬额度。全部使用隔离账本。"""
from copy import deepcopy
import json

import pandas as pd
import pytest

from common import load_config
from live import nasdaq_positions as ledger
from strategy import nasdaq_intraday as ni, nasdaq_strategy as ns


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = deepcopy(load_config())
    monkeypatch.setattr(ledger, "_path", lambda _: tmp_path / "positions.json")
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-11T12:00:00")
    monkeypatch.setattr("collector.nasdaq_collector.load_etf_daily", lambda *a: pd.DataFrame())
    monkeypatch.setattr(ns, "_oversold_depth", lambda *a, **kw: (0., 0.))
    monkeypatch.setattr(ni, "update_pause_streak", lambda *a: 0)
    return c


def fill(cfg, side="buy", shares=100, price=2., **kw):
    return ledger.record_fill(cfg, code="159941", side=side, shares=shares, price=price, **kw)


def submit(cfg, identity="o1", side="buy", shares=1000, price=2., **kw):
    return ledger.submit_order(cfg, order_id=identity, code="159941", side=side,
                               shares=shares, price=price, plan_version="v1", **kw)


def reconcile(cfg, shares=100, sellable=None, coverage="2026-10-11T12:00:00", **kw):
    return ledger.reconcile_snapshot(cfg, {"positions": {"159941": {
        "shares": shares, "sellable_shares": sellable}}, **kw}, coverage, "券商快照手工核对")


def selection(cost=1.766, two=False):
    def row(code):
        return {"code": code, "name": code, "price": 2., "fair": 2., "premium": 0.,
                "premium_anchor": 0., "premium_sigma": .02, "premium_z": 0.,
                "premium_regime_n": 60, "avg_cost": cost,
                "premium_regime": {"anchor": 0., "sigma": .02, "z": 0., "n": 60}}
    rows = [row("159941")] + ([row("513100")] if two else [])
    return {"picks": rows, "all": rows, "gate": {}}


def buys(cfg, **kw):
    return ni.build_buys(cfg, {"trend": {"score": 0.}}, selection(), {"score_dca": 0.}, **kw)


def test_idempotent_replay_does_not_write_or_refresh(cfg, monkeypatch):
    first = fill(cfg, trade_id="broker-1", filled_at="2026-10-09T10:20:00", fee=1.)
    before = ledger._path(cfg).read_bytes()
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-12T12:00:00")
    assert fill(cfg, trade_id="broker-1", filled_at="2026-10-09T10:20:00", fee=1.)["already_exists"]
    assert not first["already_exists"]
    assert ledger._path(cfg).read_bytes() == before
    assert ledger.load(cfg)["positions"]["159941"]["avg_cost"] == 2.01
    with pytest.raises(ledger.LedgerConflict):
        fill(cfg, trade_id="broker-1", price=3.)
    with pytest.raises(ledger.LedgerConflict):
        fill(cfg, trade_id="broker-1", fee=1., filled_at="2026-10-10")
    assert ledger._path(cfg).read_bytes() == before


def test_identical_independent_fills_and_batch_line_ids(cfg):
    a, b = fill(cfg), fill(cfg)
    assert a["trade_id"] != b["trade_id"]
    assert all(r["trade_id"].endswith(":1") for r in (a, b))
    fill(cfg, trade_id="batch-a:1")
    fill(cfg, trade_id="batch-a:2")
    assert fill(cfg, trade_id="batch-a:1")["already_exists"]
    assert ledger.get(cfg, "159941")["shares"] == 400


def test_legacy_wrappers_only_use_record_fill(cfg, monkeypatch):
    calls = []
    original = ledger.record_fill
    def spy(*a, **kw):
        calls.append(kw["side"])
        return original(*a, **kw)
    monkeypatch.setattr(ledger, "record_fill", spy)
    ledger.buy(cfg, "159941", 100, 2., date="2026-10-09", note="buy")
    before = ledger._path(cfg).read_bytes()
    ledger.buy(cfg, "159941", 100, 3., save_it=False)
    assert ledger._path(cfg).read_bytes() == before
    ledger.sell(cfg, "159941", 50, 3., note="sell")
    assert calls == ["buy", "buy", "sell"]
    assert ledger.get(cfg, "159941")["avg_cost"] == 2.
    assert ledger.get(cfg, "159941")["note"] == "sell"


def test_sell_cost_and_negative_cost_unchanged(cfg):
    fill(cfg, shares=200, fee=2.)
    st = ledger.load(cfg)
    st["positions"]["159941"]["avg_cost"] = -121.122
    ledger.save(cfg, st)
    fill(cfg, side="sell", shares=100, price=3., fee=1.)
    assert ledger.get(cfg, "159941")["avg_cost"] == -121.122
    assert ledger.load(cfg)["realized_cny"] == 12411.2


def test_version_conflict_and_invalid_fill_leave_bytes(cfg):
    fill(cfg)
    version = ledger.load(cfg)["_version"]
    fill(cfg)
    before = ledger._path(cfg).read_bytes()
    with pytest.raises(ledger.LedgerConflict):
        fill(cfg, expected_version=version)
    for args in ({"shares": 0}, {"shares": 1.5}, {"price": float("nan")}, {"fee": -1}, {"filled_at": "bad"}):
        with pytest.raises(ValueError):
            fill(cfg, **args)
    assert ledger._path(cfg).read_bytes() == before


def test_partial_fills_and_confirmed_cancel_reservation(cfg):
    fill(cfg)
    submit(cfg)
    assert ledger.pending_exposure(ledger.load(cfg))["submitted_pending_buy"] == 2000
    ledger.record_order_fill(cfg, "o1", shares=300, price=2., trade_id="f1", fee=1.)
    st = ledger.load(cfg)
    assert st["submitted_orders"][0]["status"] == "partial"
    assert ledger.pending_exposure(st)["submitted_pending_buy"] == 1400
    assert ledger.today_orders(cfg, date="2026-10-11")["159941"]["buy_amount"] == 800
    assert ledger.record_order_fill(cfg, "o1", shares=300, price=2., trade_id="f1", fee=1.)["already_exists"]
    ledger.cancel_order(cfg, "o1")
    assert ledger.pending_exposure(ledger.load(cfg))["submitted_pending_buy"] == 1400
    with pytest.raises(ValueError):
        ledger.cancel_order(cfg, "o1", confirmed=True)
    ledger.cancel_order(cfg, "o1", confirmed=True, evidence="券商确认撤单")
    assert ledger.pending_exposure(ledger.load(cfg))["submitted_pending_buy"] == 0
    assert ledger.load(cfg)["submitted_orders"][0]["status"] == "cancelled"
    with pytest.raises(ValueError):
        ledger.record_order_fill(cfg, "o1", shares=100, price=2., trade_id="f2")


def test_order_filled_terminal_and_overfill(cfg):
    fill(cfg)
    submit(cfg, shares=200)
    ledger.record_order_fill(cfg, "o1", shares=100, price=2., trade_id="f1")
    before = ledger._path(cfg).read_bytes()
    with pytest.raises(ValueError):
        ledger.record_order_fill(cfg, "o1", shares=101, price=2., trade_id="f2")
    assert ledger._path(cfg).read_bytes() == before
    ledger.record_order_fill(cfg, "o1", shares=100, price=2., trade_id="f2")
    assert ledger.load(cfg)["submitted_orders"][0]["status"] == "filled"
    assert ledger.pending_exposure(ledger.load(cfg))["submitted_pending_buy"] == 0
    assert ledger.record_order_fill(cfg, "o1", shares=100, price=2., trade_id="f2")["already_exists"]
    with pytest.raises(ValueError):
        ledger.cancel_order(cfg, "o1", confirmed=True, evidence="invalid")


def test_gross_buy_not_net_and_pending_budget(cfg):
    fill(cfg, shares=1000)
    fill(cfg, side="sell", shares=1000)
    st = ledger.load(cfg)
    assert st["positions"] == {}
    today = ledger.today_orders(cfg, date="2026-10-11")["159941"]
    assert today["buy_amount"] == today["sell_amount"] == 2000
    submit(cfg, shares=100)
    pending = ledger.pending_exposure(ledger.load(cfg))["submitted_pending_buy"]
    plan = buys(cfg, spent_today=today["buy_amount"], submitted_pending_buy=pending)
    assert 2000 + pending + plan["orders"][0]["amount"] <= plan["budget_total"]


def test_reserved_sell_uses_existing_exit_protocol(cfg, monkeypatch):
    fill(cfg, shares=1000)
    reconcile(cfg, 1000, sellable=1000)
    submit(cfg, side="sell", shares=400)
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: pd.DataFrame({"atr": [.02]}))
    def g():
        return ni.build_sells(cfg, pd.DataFrame([{"code": "159941", "price": 2., "premium": 0.}]),
                              ledger.holdings(cfg))["positions"][0]
    assert ni.executable_exit_shares(g(), "移动止损", 1000) == 600
    ledger.cancel_order(cfg, "o1")
    assert ni.executable_exit_shares(g(), "移动止损", 1000) == 600
    ledger.cancel_order(cfg, "o1", confirmed=True, evidence="撤单成功")
    assert ni.executable_exit_shares(g(), "移动止损", 1000) == 1000
    submit(cfg, identity="o2", side="sell", shares=800)
    with pytest.raises(ValueError):
        submit(cfg, identity="o3", side="sell", shares=300)


def test_snapshot_baseline_cash_and_no_automatic_correction(cfg, monkeypatch):
    fill(cfg, shares=1000, filled_at="2026-10-09T10:00")
    reconcile(cfg, 1000, 600, cash_cny=10000, coverage="2026-10-10T12:00")
    fill(cfg, shares=100, fee=1., filled_at="2026-10-11T10:00")
    fill(cfg, side="sell", shares=100, price=3., fee=2., filled_at="2026-10-11T11:00")
    rec = reconcile(cfg, 1000, 500, cash_cny=10097)
    assert rec["differences"] == []
    assert ledger.holdings(cfg)[0]["sellable_shares"] == 500
    before = deepcopy(ledger.load(cfg)["positions"])
    rec = reconcile(cfg, 999, cash_cny=9000)
    assert {d.get("reason") for d in rec["differences"]} >= {"cash_mismatch"}
    assert any(d.get("expected_shares") == 1000 for d in rec["differences"])
    assert ledger.load(cfg)["positions"] == before
    assert ledger.ledger_status(cfg)["status"] == "discrepancy"
    with pytest.raises(ledger.LedgerError):
        ledger.confirm_no_change(cfg, "2026-10-11T12:00", "我认为没有变化")
    assert ledger.holdings(cfg)[0]["sellable_shares"] is None
    assert reconcile(cfg, 1000, 500, cash_cny=10097)["differences"] == []


def test_snapshot_missing_and_extra_codes(cfg):
    fill(cfg)
    rec = ledger.reconcile_snapshot(cfg, {"positions": {"513100": {"shares": 100}}},
                                     "2026-10-11T12:00", "完整券商快照")
    assert len(rec["differences"]) == 2
    assert ledger.get(cfg, "159941")["shares"] == 100


def test_history_coverage_future_and_bad_snapshot(cfg):
    fill(cfg, filled_at="2026-10-11T10:00")
    assert reconcile(cfg, 0, coverage="2026-10-10T10:00")["differences"]
    for coverage in ("bad", "2027-01-01"):
        with pytest.raises(ValueError):
            reconcile(cfg, coverage=coverage)
    with pytest.raises(ValueError):
        reconcile(cfg, sellable=101)
    reconcile(cfg)
    with pytest.raises(ValueError):
        reconcile(cfg, coverage="2026-10-09")


def test_freshness_only_manual_input_never_peak_write_quote(cfg, monkeypatch):
    assert ledger.ledger_status(cfg)["status"] == "unavailable"
    fill(cfg, filled_at="2026-09-01")
    assert ledger.ledger_status(cfg)["status"] == "recorded_unverified"
    reconcile(cfg)
    assert ledger.ledger_status(cfg)["status"] == "verified"
    before = ledger.load(cfg)
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-16T12:00:00")
    ledger.refresh_peak(cfg, live={"159941": 5.})
    st = ledger.load(cfg)
    assert st["last_trade_recorded_at"] == before["last_trade_recorded_at"]
    assert st["last_trade_effective_at"] == before["last_trade_effective_at"]
    assert st["reconciliation"] == before["reconciliation"]
    assert st["peak_refreshed_at"] != before["peak_refreshed_at"]
    assert ledger.ledger_status(cfg)["status"] == "stale"
    ledger.confirm_no_change(cfg, "2026-10-16T12:00", "主动确认无变化")
    assert ledger.ledger_status(cfg)["status"] == "verified"
    assert ledger.ledger_status(cfg)["coverage_through"] == "2026-10-16T12:00"
    assert ledger.holdings(cfg)[0]["sellable_shares"] is None


@pytest.mark.parametrize("state", ["stale", "discrepancy", "unavailable", "recorded_unverified", "verified"])
@pytest.mark.parametrize("renderer", ["daily", "intraday"])
def test_both_briefs_ledger_and_quote_freshness_independent(cfg, state, renderer):
    p = {"ledger_status": {"status": state, "last_trade_recorded_at": "录入时间", "coverage_through": "核验覆盖"},
         "pool": [{"code": "159941", "quote_at": "行情时间", "nav_date": "净值真实估值日"}],
         "premium_table": [{"code": "159941", "quote_at": "行情时间", "nav_date": "净值真实估值日"}]}
    from live.nasdaq_intraday_brief import build_sections as intraday
    from live.nasdaq_brief import build_sections as daily
    text = "\n".join((daily if renderer == "daily" else intraday)(p, brief_mode="full"))
    assert "账本状态" in text and state in text
    assert "录入时间" in text and "核验覆盖" in text and "行情时间" in text and "净值真实估值日" in text
    if state != "verified":
        assert "⚠️" in text and "数量待核实" in text


@pytest.mark.parametrize("value", [500000, 600000])
def test_cap_zero_explicit_reason_no_sale(cfg, value):
    p = buys(cfg, strategy_market_value_cny=value)
    assert p["orders"][0]["shares"] == p["orders"][0]["amount"] == 0
    assert p["paused_reason"] == p["orders"][0]["reason"] == "strategy_cap_reached"
    d = ns.dca_plan(cfg, {"score_dca": 0.}, selection(), strategy_market_value_cny=value)
    assert d["total_amount"] == 0 and d["reason"] == "strategy_cap_reached"
    assert "sells" not in p and "sells" not in d
    from live.nasdaq_intraday_brief import build_sections
    assert "strategy_cap_reached" in "\n".join(build_sections({"buys": p}, brief_mode="full"))


@pytest.mark.parametrize("remaining,expected", [(99, 0), (200, 100), (1000, 500)])
def test_cap_has_priority_over_share_floor(cfg, remaining, expected):
    p = buys(cfg, strategy_market_value_cny=500000-remaining)
    o = p["orders"][0]
    assert o["shares"] == expected < cfg["nasdaq"]["intraday"]["share_min"]
    assert o["amount"] <= remaining
    assert o["account_limited"]
    if remaining < 200:
        assert o["reason"] == "strategy_cap_reached"


def test_pending_occupies_strategy_cap_and_daily_budget(cfg):
    p = buys(cfg, strategy_market_value_cny=499000, submitted_pending_buy=800)
    assert p["orders"][0]["amount"] == 200
    assert p["strategy_market_value_cny"] + p["submitted_pending_buy"] + p["orders"][0]["amount"] == 500000
    d = ns.dca_plan(cfg, {"score_dca": 0.}, selection(), spent_today=100,
                    strategy_market_value_cny=499000, submitted_pending_buy=800)
    assert d["total_amount"] <= 200


def test_cap_unconfigured_is_explicit(cfg):
    cfg["account"]["strategy_cap_cny"] = None
    p = buys(cfg, strategy_market_value_cny=600000)
    assert p["account_reason"] == "strategy_cap_unconfigured"
    assert p["orders"][0]["shares"] > 0
    d = ns.dca_plan(cfg, {"score_dca": 0.}, selection(), strategy_market_value_cny=600000)
    assert d["account_reason"] == "strategy_cap_unconfigured" and d["total_amount"] > 0
    from live.nasdaq_intraday_brief import build_sections
    assert "未配置" in "\n".join(build_sections({"buys": p}, brief_mode="full"))
    del cfg["account"]
    assert buys(cfg)["account_reason"] == "strategy_cap_unconfigured"


def test_cost_does_not_enter_buy_pricing_or_quantity(cfg):
    def run(cost):
        sel = selection(cost, two=True)
        return (ni.build_buys(cfg, {"trend": {"score": 0.}}, sel, {"score_dca": 0.},
                             strategy_market_value_cny=100000),
                ns.dca_plan(cfg, {"score_dca": 0.}, sel, strategy_market_value_cny=100000))
    a, b = run(1.766), run(-121.122)
    for key in ("base_price", "target_price", "base_shares", "add_shares", "shares", "amount"):
        assert a[0]["orders"][0][key] == b[0]["orders"][0][key]
    assert a[1]["total_amount"] == b[1]["total_amount"]
    assert len(a[0]["orders"]) == 1
    assert all(o["shares"] == 0 for o in a[0]["alternates"])
    assert sum(x["amount"] for x in a[1]["per_etf"].values()) == a[1]["total_amount"]


def test_all_holdings_same_snapshot_value_and_missing_price_blocks(cfg):
    fill(cfg, shares=48000)
    ledger.buy(cfg, "513100", 100, 2.)
    st = ledger.load(cfg)
    st["positions"]["513100"]["avg_cost"] = -121.122
    ledger.save(cfg, st)
    quotes = [{"code": "159941", "price": 2.}, {"code": "513100", "price": 3.}]
    c = ledger.account_constraints(cfg, st, quotes)
    assert c["strategy_market_value_cny"] == 96300
    missing = ledger.account_constraints(cfg, st, quotes[:1])
    assert missing["strategy_market_value_cny"] is None
    p = buys(cfg, **missing)
    assert p["orders"][0]["shares"] == 0
    assert p["paused_reason"] == "strategy_market_value_unavailable"


def test_unknown_sellable_never_becomes_held(cfg):
    fill(cfg)
    reconcile(cfg)
    h = ledger.holdings(cfg)[0]
    assert h["shares"] == 100 and h["sellable_shares"] is None
    group = {"shares": 100, "sellable_shares": None, "tranches": []}
    assert ni.executable_exit_shares(group, "移动止损", 100) == 0


def test_intent_confirmation_and_issued_alternatives_not_added(cfg):
    fill(cfg)
    p = buys(cfg)
    version = ledger.register_issued_intents(cfg, {"buys": p})
    st = ledger.load(cfg)
    assert len(st["unresolved_intents"]) == 1
    intent = st["unresolved_intents"][0]
    assert intent["plan_version"] == version
    assert ledger.pending_exposure(st)["submitted_pending_buy"] == 0
    ledger.register_issued_intents(cfg, {"buys": p})
    assert len(ledger.load(cfg)["unresolved_intents"]) == 1
    ledger.submit_order(cfg, order_id="submitted", code=intent["code"], side="buy",
                        shares=intent["shares"], price=intent["price"], plan_version=version, intent_id=intent["id"])
    assert ledger.load(cfg)["unresolved_intents"] == []
    ledger.register_issued_intents(cfg, {"buys": p})
    assert ledger.load(cfg)["unresolved_intents"] == []
    ledger.record_intent(cfg, intent_id="i2", code="159941", side="buy", shares=100, price=2., plan_version="v2")
    ledger.resolve_intent(cfg, "i2", "未下单")
    assert ledger.load(cfg)["unresolved_intents"] == []


@pytest.mark.parametrize("field,value", [("submitted_orders", {}), ("unresolved_intents", [None]),
                                          ("reconciliation", []), ("submitted_orders", [{"id": "bad"}])])
def test_new_corruption_never_overwritten(cfg, field, value):
    fill(cfg)
    p = ledger._path(cfg)
    data = json.loads(p.read_text())
    data[field] = value
    p.write_text(json.dumps(data))
    before = p.read_bytes()
    with pytest.raises(ledger.LedgerError):
        fill(cfg)
    assert p.read_bytes() == before


def test_cli_help_and_dispatch(cfg, monkeypatch, capsys, tmp_path):
    from scripts import nasdaq_pos as cli
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    def run(args):
        monkeypatch.setattr("sys.argv", ["nasdaq_pos.py"] + args)
        return cli.main()
    assert run(["fill", "159941", "100", "2", "--side", "buy", "--trade-id", "cli1", "--fee", "1", "--filled-at", "2026-10-09T10:00"]) == 0
    assert run(["fill", "159941", "100", "2", "--side", "buy", "--trade-id", "cli1", "--fee", "1", "--filled-at", "2026-10-09T10:00"]) == 0
    assert "已存在" in capsys.readouterr().out
    f = tmp_path / "snapshot.json"
    f.write_text(json.dumps({"positions": {"159941": {"shares": 100}}}))
    assert run(["reconcile", "--snapshot", str(f), "--coverage-through", "2026-10-11T12:00", "--evidence", "快照"]) == 0
    assert run(["no-change", "--coverage-through", "2026-10-11T12:00", "--evidence", "确认"]) == 0
    assert run(["status"]) == 0
    text = capsys.readouterr().out
    assert "written_at" in text and "coverage_through" in text and "verified" in text
    monkeypatch.setattr("sys.argv", ["nasdaq_pos.py", "--help"])
    with pytest.raises(SystemExit):
        cli.parse_args()
    assert "未回填" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["daily", "intraday"])
def test_real_controller_threads_caps_pending_and_status(cfg, monkeypatch, entry):
    fill(cfg, shares=249500, filled_at="2026-10-09")
    submit(cfg, shares=500)  # 市值499000 + 未决1000 = 额度500000
    monkeypatch.setattr("collector.nasdaq_collector.load_premium", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr("collector.nasdaq_collector.premium_regime", lambda *a, **kw: {"anchor": 0., "sigma": .02, "z": 0., "n": 60})
    monkeypatch.setattr(ns, "select_etfs", lambda *a, **kw: selection())
    monkeypatch.setattr(ns, "trend_signal", lambda *a, **kw: {"action": "持有"})
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: pd.DataFrame({"atr": [.02]}))
    snapshot = {"ok": True, "asof": "2026-10-11", "score_dca": 0.}
    monkeypatch.setattr("strategy.nasdaq_factors.latest_snapshot", lambda *a, **kw: snapshot)
    if entry == "daily":
        p = ns.run(cfg, snapshot=snapshot)
        assert p["dca"]["reason"] == "strategy_cap_reached"
    else:
        frame = pd.DataFrame([{**selection()["all"][0], "nav_date": "2026-10-09", "nav_stale_days": 2, "date":"2026-10-11", "volume":100., "time":"10:30:00"}])
        p = ni.plan(cfg, snap={"asof": "2026-10-11 10:30", "etf": frame})
    assert p["buys"]["strategy_market_value_cny"] == 499000
    assert p["buys"]["submitted_pending_buy"] == 1000
    assert p["buys"]["paused_reason"] == "strategy_cap_reached"
    assert p["buys"]["orders"][0]["shares"] == 0
    assert p["sells"]["positions"][0]["shares"] == 249500
    assert p["ledger_status"]["last_trade_effective_at"] == "2026-10-09"


def test_daily_amount_never_rounds_above_cap(cfg):
    d = ns.dca_plan(cfg, {"score_dca": 0.}, selection(), strategy_market_value_cny=499999.995)
    assert d["total_amount"] == 0


def test_snapshot_reconstructs_backfilled_receipts_after_verified_baseline(cfg):
    fill(cfg, filled_at="2026-10-09T10:00")
    reconcile(cfg, coverage="2026-10-10T12:00")
    # 基线按回执行号而非日期去重：晚录入的独立成交仍须计入。
    fill(cfg, shares=50, filled_at="2026-10-09T11:00")
    assert reconcile(cfg, 150)["differences"] == []
    assert ledger.get(cfg, "159941")["shares"] == 150


def test_new_fill_invalidates_previous_sellable_even_same_recorded_second(cfg):
    fill(cfg)
    reconcile(cfg, sellable=100)
    fill(cfg, shares=100)
    assert ledger.holdings(cfg)[0]["sellable_shares"] is None


@pytest.mark.parametrize("dry_run", [True, False])
def test_local_brief_never_registers_issued_intents(cfg, tmp_path, dry_run, capsys):
    from live import nasdaq_intraday_brief as brief
    cfg["paths"]["nasdaq_dir"] = str(tmp_path)
    fill(cfg)
    p = {"asof": "2026-10-11", "buys": buys(cfg)}
    before = ledger._path(cfg).read_bytes()
    brief.process_run(cfg, p, dry_run=dry_run)
    assert capsys.readouterr().out.strip() == brief.render_text(p).strip()
    assert ledger._path(cfg).read_bytes() == before
    assert not ledger.load(cfg)["unresolved_intents"]
    assert (tmp_path / "intraday").exists() is not dry_run


def test_unconfigured_product_interface_and_existing_overcommit_visible(cfg):
    assert cfg["account"]["strategy_cap_cny"] == 500000
    assert cfg["account"]["product_caps_cny"] == {}
    assert ns.product_cap_cny(cfg, "159941") is None
    p = buys(cfg, spent_today=100000, submitted_pending_buy=1000)
    assert p["budget_overcommitted"]
    assert p["orders"][0]["shares"] == 0
    from live.nasdaq_intraday_brief import account_section
    assert "超过当前获准日预算" in account_section({"buys": p})
    d = ns.dca_plan(cfg, {"score_dca": 0.}, selection(), spent_today=100000, submitted_pending_buy=1000)
    assert d["budget_overcommitted"] and d["total_amount"] == 0


def test_replay_after_concurrent_writer_returns_existing_marker(cfg, monkeypatch):
    fill(cfg)
    save = ledger.save
    def concurrent(c, state):
        monkeypatch.setattr(ledger, "save", save)
        fill(c, trade_id="race", filled_at="2026-10-10")
        return save(c, state)
    monkeypatch.setattr(ledger, "save", concurrent)
    assert fill(cfg, trade_id="race", filled_at="2026-10-10")["already_exists"]
    assert ledger.get(cfg, "159941")["shares"] == 200


def test_no_change_does_not_discard_known_cash_baseline(cfg):
    fill(cfg)
    reconcile(cfg, cash_cny=10000)
    ledger.confirm_no_change(cfg, "2026-10-11T12:00", "无变化")
    assert ledger.load(cfg)["reconciliation"]["baseline"]["cash_cny"] == 10000
    assert any(d.get("reason") == "cash_mismatch" for d in reconcile(cfg, cash_cny=9000)["differences"])
