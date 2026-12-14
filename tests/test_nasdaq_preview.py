"""在隔离目录验证简报预览不写净值、行情、持仓及其辅助文件。"""
import json

import pandas as pd
import pytest

from collector import nasdaq_collector as daily
from collector import nasdaq_realtime as realtime
from live import nasdaq_positions as ledger


@pytest.fixture
def cfg(tmp_path):
    return {"_preview": True, "paths": {"nasdaq_dir": str(tmp_path / "nasdaq")}}


def test_preview_uninitialized_is_not_an_empty_position(cfg, tmp_path):
    state = ledger.load(cfg)
    assert state["_status"] == "missing_uninitialized"
    with pytest.raises(ledger.LedgerError):
        ledger.holdings(cfg, state)
    with pytest.raises(ledger.LedgerError, match="只读"):
        ledger.buy(cfg, "159941", 100, 1.2)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("invalid", ["{", '{"positions": []}'])
def test_preview_fails_closed_without_sidecar_files(cfg, invalid):
    path = ledger._path(cfg)
    path.parent.mkdir()
    path.write_text(invalid)
    with pytest.raises(ledger.LedgerError, match="corrupt"):
        ledger.load(cfg)
    assert list(path.parent.iterdir()) == [path] and path.read_text() == invalid
    path.rename(path.with_suffix(".json.bak"))
    with pytest.raises(ledger.LedgerError, match="已初始化账本丢失"):
        ledger.load(cfg)
    assert list(path.parent.iterdir()) == [path.with_suffix(".json.bak")]


def test_preview_migrates_and_updates_peak_in_memory_only(cfg):
    path = ledger._path(cfg)
    path.parent.mkdir()
    original = {"positions": {"159941": {"code": "159941", "shares": 100, "avg_cost": 1., "peak": 1.}},
                "updated": "2026-01-02 12:00:00"}
    path.write_text(json.dumps(original))
    snapshot = ledger.load(cfg)
    assert snapshot["last_trade_recorded_at"] == original["updated"]
    result = ledger.refresh_peak(cfg, st=snapshot, live={"159941": 2.})
    assert result["positions"]["159941"]["peak"] == 2.
    assert snapshot["positions"]["159941"]["peak"] == 1.
    assert "peak_refreshed_at" not in result
    assert ledger.register_issued_intents(cfg, {"buys": {"orders": [
        {"code": "159941", "base_shares": 100, "base_price": 2.}]}}) is None
    with pytest.raises(ledger.LedgerError, match="只读"):
        ledger.save({**cfg, "_preview": False}, result)
    assert list(path.parent.iterdir()) == [path] and json.loads(path.read_text()) == original

    normal = {**cfg, "_preview": False}
    migrated = ledger.load(normal)
    assert path.with_suffix(".initialized").exists() and path.with_suffix(".lock").exists()
    assert migrated["unresolved_intents"] == [] and migrated["log"] == []
    ledger.refresh_peak(normal, st=migrated, live={"159941": 2.1})
    assert ledger.load(normal)["positions"]["159941"]["peak"] == 2.1


def test_preview_nav_refresh_and_realtime_do_not_write(cfg, tmp_path, monkeypatch):
    fresh = {"159941": {"nav": 1.5, "nav_date": "2026-01-02"}}
    monkeypatch.setattr(realtime, "fetch_nav_basis", lambda *a: fresh)
    monkeypatch.setattr(daily, "pool_codes", lambda cfg: ["159941"])
    monkeypatch.setattr(realtime, "fetch_etf_realtime", lambda codes: pd.DataFrame())
    monkeypatch.setattr(realtime, "fetch_futures_realtime", lambda: pd.DataFrame())
    monkeypatch.setattr(realtime, "intraday_lead", lambda *a: {})
    monkeypatch.setattr(realtime, "_append_realtime", lambda *a: pytest.fail("预览不可追加实时快照"))
    realtime.snapshot(cfg, save=True)
    assert not list(tmp_path.iterdir())
    path = realtime._nav_basis_path(cfg)
    path.parent.mkdir()
    old = {"asof": "2000-01-01", "basis": {}}
    path.write_text(json.dumps(old))
    assert realtime.load_nav_basis(cfg, refresh=True) == fresh
    assert json.loads(path.read_text()) == old
    assert realtime.load_nav_basis({**cfg, "_preview": False}) == fresh
    assert json.loads(path.read_text())["basis"] == fresh
