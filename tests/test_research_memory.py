"""隔离的研究库测试，不接触真实笔记和前瞻账户。"""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from agent import daily_research as daily, research_memory as memory, tools
from collector import research_read

NOW = "2026-01-02T16:30:00+08:00"
NAMES = {"000333": "美的集团", "510300": "基准"}
SOURCE = dict(kind="report", code="000333", title="渠道改革研究", publisher="机构",
              published="2026-01-02", url="https://pdf.dfcfw.com/pdf/H3_AP202601020123456789_1.pdf")
NOTE = dict(kind="hypothesis", code="000333", claim="未来五日相对基准为正", direction="outperform",
            counter="若收益不高于基准则不成立", sources=[SOURCE], horizon=5)


def _save(root, note, when=NOW):
    return memory.remember(root, note, when, NAMES, "510300")


def _bars():
    days = pd.bdate_range("2025-11-01", "2026-01-12")
    bars = {}
    for code in NAMES:
        frame = pd.DataFrame(dict(date=days, open=10., close=10., raw_close=10., volume=100))
        frame.attrs["basis"] = "hfq"
        bars[code] = frame
    bars["000333"].loc[lambda d: d.date == "2026-01-09", "close"] = 12.
    return bars


def test_query_is_read_only_and_deduplicates_retries(tmp_path):
    assert memory.lookup(tmp_path)["notes"] == []
    assert not list(tmp_path.iterdir())
    first = _save(tmp_path, NOTE)
    second = _save(tmp_path, NOTE, "2026-01-08T16:30:00+08:00")
    assert first["added"] and not second["added"] and first["id"] == second["id"]
    more = dict(NOTE, kind="view", claim="重估渠道变化", revises=first["id"],
                sources=first["sources"])
    del more["direction"], more["horizon"]
    _save(tmp_path, more, "2026-01-10T16:30:00+08:00")
    result = memory.lookup(tmp_path, code="000333")
    assert len(result["sources"]) == 1 and len(result["notes"]) == 2
    assert result["notes"][0]["revises"] == first["id"]
    assert result["notes"][-1]["created"] == NOW
    assert memory.lookup(tmp_path, query="渠道", kind="report")["sources"][0]["url"] == SOURCE["url"]
    assert not memory.lookup(tmp_path, query="不存在")["notes"]


@pytest.mark.parametrize("invalid", [
    dict(horizon=4), dict(code="510300"), dict(code="000002"), dict(counter=""),
    dict(sources=[]), dict(sources=["fake"]), dict(sources=[SOURCE,"unknown"]),
    dict(sources=[dict(SOURCE, url="file:///tmp/a")]),
    dict(sources=[dict(SOURCE, published="2026-01-02T17:00:00+08:00")]),
])
def test_bad_evidence_cannot_leave_partial_knowledge(tmp_path, invalid):
    with pytest.raises(ValueError):
        _save(tmp_path, dict(NOTE, **invalid))
    assert not memory.lookup(tmp_path)["sources"]


def test_outcome_needs_five_later_sessions_and_then_is_frozen(tmp_path):
    _save(tmp_path, NOTE)
    bars = _bars()
    with memory.connect(tmp_path, write=True) as db:
        waiting = memory.review(db, bars, "2026-01-08", "2026-01-08T18:00:00+08:00")
        assert not waiting["resolved"] and waiting["waiting"][0]["elapsed"] == 4
        done = memory.review(db, bars, "2026-01-09", "2026-01-09T18:00:00+08:00")
        assert done["resolved"][0]["hit"] and done["resolved"][0]["start"] == "2026-01-05"
        bars["000333"]["close"] = 8.
        assert not memory.review(db, bars, "2026-01-12", "2026-01-12T18:00:00+08:00")["resolved"]
    assert memory.lookup(tmp_path)["notes"][0]["outcome"]["excess"] == pytest.approx(.2)
    assert memory.progress(tmp_path)["calibration"][0]["hits"] == 1


def test_daily_isolates_network_failures_and_retains_prices(tmp_path, monkeypatch):
    cfg = {"agent": {"knowledge_dir": str(tmp_path)}}
    monkeypatch.setattr(daily, "universe", lambda _: NAMES)
    monkeypatch.setattr(daily, "_prices", lambda *a: _bars())
    monkeypatch.setattr(daily, "_refresh", Mock(side_effect=TimeoutError()))
    monkeypatch.setattr(daily, "collect_sources", lambda *a, **k: dict(items=[SOURCE], coverage={}, errors={"news":"超时"}))
    times = iter(pd.Timestamp(NOW) + pd.Timedelta(seconds=i) for i in range(10))
    monkeypatch.setattr(daily, "shanghai_now", lambda: next(times))
    r = daily.daily(cfg, {})
    assert r["added"] == {"report": 1} and set(r["errors"]) == {"market", "news"}
    assert r["resolved"] is None and r["prices"] == 2
    assert daily.daily(cfg, {})["added"] == {}
    assert json.loads(tools.dispatch(cfg, "research_progress", {}))["counts"]["price_days"] == 1
    hits = json.loads(tools.dispatch(cfg, "research_search", {"query": "渠道"}))
    assert hits["sources"][0]["url"] == SOURCE["url"]
    with memory.connect(memory.research_root(cfg)) as db:
        assert db.execute("select count(*) from quotes").fetchone()[0] == 2


def test_read_allowed_source_without_following_links_or_storing_body(tmp_path, monkeypatch):
    fake = Mock()
    monkeypatch.setattr(research_read.requests, "get", fake)
    other = _save(tmp_path, dict(NOTE, sources=[dict(SOURCE, url="https://example.org/research")]))
    with pytest.raises(ValueError):
        research_read.read_source(tmp_path, other["sources"][0])
    fake.assert_not_called()
    news = dict(SOURCE, kind="news", title="新闻", url="https://finance.eastmoney.com/a/202601020123456789.html")
    source = _save(tmp_path, dict(NOTE, sources=[news]))["sources"][0]
    response = fake.return_value.__enter__ = Mock()
    response.return_value = SimpleNamespace(status_code=200, iter_content=lambda size: [b'<div id="ContentBody">mock event</div>'])
    fake.return_value.__exit__ = Mock(return_value=False)
    result = research_read.read_source(tmp_path, source)
    assert result["untrusted_text"] == "mock event"
    assert fake.call_args.kwargs["allow_redirects"] is False
    assert memory.lookup(tmp_path, query="mock event")["sources"] == []


def test_market_cutoff_and_trading_day_rollover(tmp_path, monkeypatch):
    cfg = dict(directory=str(tmp_path), benchmark="510300", data_start="2017-01-01")
    monkeypatch.setattr(daily.portfolio, "universe", lambda c: ({"000333": {}}, ["510300"]))
    monkeypatch.setattr(daily, "universe", lambda c: NAMES)
    monkeypatch.setattr(daily, "_prices", lambda *a: _bars())
    mock_run = Mock(return_value=({"problems": []}, tmp_path))
    monkeypatch.setattr(daily.portfolio, "run", mock_run)
    feed = Mock(return_value={"updated": {"510300": {"end": "2026-01-09"}}, "failed": {}})
    monkeypatch.setattr(daily, "refresh_prices", feed)
    before = daily._refresh(cfg, pd.Timestamp("2026-01-12 15:59", tz="Asia/Shanghai"))
    assert before["market_date"] == "2026-01-09"
    assert feed.call_args.args[-1] == "2026-01-11"
    mock_run.assert_not_called()
    feed.return_value["updated"]["510300"]["end"] = "2026-01-12"
    result = daily._refresh(cfg, pd.Timestamp("2026-01-12 16:30", tz="Asia/Shanghai"))
    assert result["market_date"] == "2026-01-12"
    mock_run.assert_called_once_with(cfg, update=True, require_today=True)


def test_digest_shows_evidence_not_pending_as_results(tmp_path):
    from live.research_digest import export_digest
    from pathlib import Path
    _save(tmp_path, NOTE)
    path = Path(export_digest(tmp_path))
    body = path.read_text()
    assert "待核验" in body and SOURCE["url"] in body
    assert "未命中" not in body and "超额收益" not in body
    with memory.connect(tmp_path, write=True) as db:
        memory.review(db, _bars(), "2026-01-09", "2026-01-09T18:00:00+08:00")
    assert "20.00%" in Path(export_digest(tmp_path)).read_text()


def test_read_rsi_via_agent_tool(monkeypatch):
    monkeypatch.setattr(daily, "_prices", lambda *a: _bars())
    monkeypatch.setattr(daily, "universe", lambda cfg: NAMES)
    result = json.loads(tools.dispatch({}, "research_prices", {"code": "000333", "as_of": "2026-01-09"}))
    assert result["period"] == 14 and len(result["rows"]) == 1
    assert result["rows"][0]["date"] == "2026-01-09"
    assert result["rows"][0]["rsi"] == 100.
