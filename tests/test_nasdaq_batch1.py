"""批次1：退出路径、账本失败保护、政策分离、时间语义。"""
import itertools
import json
from copy import deepcopy

import pandas as pd
import pytest

from common import load_config
from live import nasdaq_positions as ledger
from strategy.nasdaq_intraday import build_sells, executable_exit_shares


@pytest.fixture
def cfg():
    return deepcopy(load_config())


@pytest.fixture
def account(cfg, tmp_path, monkeypatch):
    p = tmp_path / "positions.json"
    monkeypatch.setattr(ledger, "_path", lambda c: p)
    monkeypatch.setattr("collector.nasdaq_collector.load_etf_daily", lambda *a: pd.DataFrame())
    return p


@pytest.fixture
def market(monkeypatch):
    pool = {"buy_hard_halt": .20, "premium_exit_policy": {"enabled": False}}
    monkeypatch.setattr("collector.nasdaq_collector.load_pool", lambda c: pool)
    monkeypatch.setattr("strategy.nasdaq_strategy.trend_frame", lambda *a, **kw:
                        pd.DataFrame({"atr": [.0248]}))
    return pool


def group(cfg, shares=48000, cost=1.766, premium=.25):
    return build_sells(cfg, pd.DataFrame([{"code": "159941", "price": 1.769,
                                         "premium": premium}]),
                       [{"code": "159941", "shares": shares, "avg_cost": cost,
                         "peak": 1.769}])["positions"][0]


@pytest.mark.parametrize("before,expected", [([], 48000), (["止盈1"], 28800),
                                              (["止盈1", "止盈2"], 14400)])
def test_protection_paths(cfg, market, before, expected):
    g = group(cfg)
    remaining = g["shares"]
    for kind in before:
        remaining -= executable_exit_shares(g, kind, remaining)
    assert executable_exit_shares(g, "移动止损", remaining) == expected
    assert g["execution_protocol"]["independent_orders_allowed"] is False
    assert g["protection_scope"]["quantity_basis"] == "all_confirmed_remaining"
    assert sum(t["allocation_shares"] for t in g["tranches"]) == 48000


@pytest.mark.parametrize("shares", [50, 100, 150, 48000])
def test_every_exit_order_bounded(cfg, market, shares):
    g = group(cfg, shares)
    for path in itertools.permutations(t["kind"] for t in g["tranches"]):
        remaining = shares
        for kind in path:
            remaining -= executable_exit_shares(g, kind, remaining)
            assert remaining >= 0
        assert remaining == 0
    assert executable_exit_shares(g, "移动止损", shares, reserved_shares=shares) == 0


def test_partial_fill_and_negative_cost(cfg, market):
    g = group(cfg)
    assert executable_exit_shares(g, "止盈1", 47900, filled_shares=100) == 19100
    assert executable_exit_shares(g, "移动止损", 47900, reserved_shares=19100) == 28800
    g = group(cfg, 100, -121.122)
    assert g["pnl_pct"] is None
    assert [t["kind"] for t in g["tranches"]] == ["移动止损"]
    assert executable_exit_shares(g, "移动止损", 100) == 100


@pytest.mark.parametrize("renderer", ["intraday", "daily"])
def test_briefs_explicit_scope(cfg, market, renderer):
    g = group(cfg)
    if renderer == "intraday":
        from live.nasdaq_intraday_brief import sell_sections
        text = "\n".join(sell_sections({"positions": [g]}))
    else:
        from live.nasdaq_brief import build_sections
        text = "\n".join(build_sections({"sells": {"positions": [g]}}, brief_mode="full"))
    assert "触发时全部已确认可卖余仓" in text and "互斥退出组" in text
    assert "跌破清仓" not in text


def test_independent_premium_policy(cfg, market):
    assert "溢价减仓" not in [t["kind"] for t in group(cfg)["tranches"]]
    market["premium_exit_policy"] = {"enabled": True, "threshold": .30, "fraction": .25}
    assert "溢价减仓" not in [t["kind"] for t in group(cfg)["tranches"]]
    market["buy_hard_halt"] = .90
    g = group(cfg, premium=.31)
    trim = next(t for t in g["tranches"] if t["kind"] == "溢价减仓")
    assert trim["shares"] == 12000 and trim["frac"] == .25


def test_trend_policy_and_buy_halt(cfg, market, monkeypatch):
    from strategy import nasdaq_strategy as ns
    from strategy.nasdaq_strategy import choose_etf
    assert choose_etf(cfg, [{"code": "159941", "premium": .21, "premium_z": 0.}]) is None
    frame = pd.DataFrame({"date": pd.date_range("2026-07-01", periods=80),
                          "trend_up": True, "breakout": True, "er": .5,
                          "vol_ok": True, "close": 2., "ma": 1.9})
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: frame)
    monkeypatch.setattr(ns, "_simulate_state", lambda *a: (True, 1.8, 2.))
    def action(prem):
        return ns.trend_signal(cfg, "159941", {"score": 0.}, prem,
                               regime={"z": 4., "anchor": .08, "n": 60})["action"]
    assert action(.25) == "持有"
    market["premium_exit_policy"] = {"enabled": True, "threshold": .30, "fraction": .25}
    assert action(.25) == "持有"
    assert action(.31) == "减仓"


@pytest.mark.parametrize("bad", ['{', '{}', '{"positions": []}',
    '{"positions":{"159941":{"code":"159941","shares":"100","avg_cost":1,"peak":2}}}',
    '{"positions":{"159941":{"code":"159941","shares":100,"avg_cost":NaN,"peak":2}}}',
    '{"positions":{"159941":{"code":"513100","shares":100,"avg_cost":1,"peak":2}}}'])
def test_corrupt_never_overwrites(cfg, account, bad):
    ledger.buy(cfg, "159941", 100, 1.)
    good = ledger.load(cfg)
    account.write_text(bad)
    for call in (lambda: ledger.load(cfg), lambda: ledger.buy(cfg, "159941", 100, 1.),
                 lambda: ledger.sell(cfg, "159941", 100, 1.),
                 lambda: ledger.refresh_peak(cfg), lambda: ledger.save(cfg, good),
                 lambda: ledger.refresh_peak(cfg, st=good)):
        with pytest.raises(ledger.LedgerError):
            call()
        assert account.read_text() == bad
    assert account.with_suffix(".json.corrupt").read_text() == bad
    assert account.with_suffix(".json.diagnostic").exists()
    assert account.with_suffix(".json.bak").exists()


def test_missing_and_valid_empty(cfg, account):
    st = ledger.load(cfg)
    assert st["_status"] == "missing_uninitialized"
    with pytest.raises(ledger.LedgerError):
        ledger.holdings(cfg, st)
    account.write_text('{"positions": {}}')
    st = ledger.load(cfg)
    assert st["_status"] == "valid_empty"
    assert ledger.holdings(cfg, st) == []
    account.unlink()
    for call in (lambda: ledger.load(cfg), lambda: ledger.buy(cfg, "159941", 100, 1.),
                 lambda: ledger.refresh_peak(cfg), lambda: ledger.save(cfg, st)):
        with pytest.raises(ledger.LedgerError):
            call()
    assert not account.exists()


def test_versions_reject_stale_writer(cfg, account):
    ledger.buy(cfg, "159941", 100, 1.)
    first, second = ledger.load(cfg), ledger.load(cfg)
    ledger.refresh_peak(cfg, st=first, live={"159941": 2.})
    before = account.read_bytes()
    with pytest.raises(ledger.LedgerConflict):
        ledger.refresh_peak(cfg, st=second, live={"159941": 3.})
    assert account.read_bytes() == before


def test_trade_times_and_peak(cfg, account, monkeypatch):
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-11T12:00:00")
    ledger.buy(cfg, "159941", 100, 1., date="2026-10-04")
    before = ledger.load(cfg)
    assert before["last_trade_effective_at"] == "2026-10-04"
    assert before["last_trade_recorded_at"] == "2026-10-11T12:00:00"
    for hour in (13, 14, 15):
        monkeypatch.setattr(ledger, "_now", lambda: f"2026-10-11T{hour}:00:00")
        st = ledger.refresh_peak(cfg, live={"159941": 2.})
        assert st["last_trade_recorded_at"] == before["last_trade_recorded_at"]
        assert st["last_trade_effective_at"] == before["last_trade_effective_at"]
        assert st["written_at"] != before["written_at"]
    ledger.sell(cfg, "159941", 50, 2., date="2026-10-05")
    assert ledger.load(cfg)["last_trade_effective_at"] == "2026-10-05"


def test_old_migration_idempotent(cfg, account, monkeypatch):
    account.write_text(json.dumps({"updated": "2026-09-01 10:00:00", "positions": {}}))
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-11T12:00:00")
    first = ledger.load(cfg)
    assert first["last_trade_recorded_at"] == "2026-09-01 10:00:00"
    assert first["last_trade_effective_at"] is None
    assert first["written_at"] == "2026-10-11T12:00:00"
    before = account.read_bytes()
    monkeypatch.setattr(ledger, "_now", lambda: "2026-10-12T12:00:00")
    assert ledger.load(cfg) == first
    assert account.read_bytes() == before


@pytest.mark.parametrize("entry", ["daily", "intraday"])
@pytest.mark.parametrize("state", ["corrupt", "deleted", "uninitialized"])
def test_controllers_fail_closed(cfg, account, entry, state):
    if state != "uninitialized":
        ledger.buy(cfg, "159941", 100, 1.)
        if state == "corrupt":
            account.write_text('{')
        else:
            account.unlink()
    from strategy.nasdaq_strategy import run
    from strategy.nasdaq_intraday import plan
    with pytest.raises(ledger.LedgerError):
        (run if entry == "daily" else plan)(cfg, **(
            {"snapshot": {"asof": "2026-10-11"}} if entry == "daily"
            else {"snap": {"asof": "2026-10-11", "etf": pd.DataFrame()}}))
    if state == "corrupt":
        assert account.read_text() == '{'
    else:
        assert not account.exists()



def test_corrupt_then_deleted_stays_unknown(cfg, account):
    account.write_text('{')
    with pytest.raises(ledger.LedgerError):
        ledger.load(cfg)
    account.unlink()
    with pytest.raises(ledger.LedgerError, match="已初始化账本丢失"):
        ledger.buy(cfg, "159941", 100, 1.)
    assert not account.exists()


def test_uninitialized_lookup_unknown(cfg, account):
    with pytest.raises(ledger.LedgerError, match="数量未知"):
        ledger.get(cfg, "159941")
    with pytest.raises(ledger.LedgerError, match="数量未知"):
        ledger.today_orders(cfg)
