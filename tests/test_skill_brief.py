"""Agent 通过固定的本地预览命令取简报，返回 JSON，不允许调用方传入任意脚本。"""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ENTRY = Path(__file__).resolve().parents[1] / "skills/stock-research/scripts/research.py"


@pytest.mark.parametrize("kind,script,flags", [
    ("nasdaq-daily", "run_nasdaq_daily.py", []),
    ("nasdaq-review", "run_nasdaq_review.py", []),
    ("nasdaq-intraday", "run_nasdaq_intraday.py", ["--skip-collect"]),
])
def test_default_brief_calls_only_preview(kind, script, flags, monkeypatch, capsys):
    def fake_run(argv, **kwargs):
        assert Path(argv[1]) == ENTRY.parents[3] / "scripts" / script
        assert argv[2:] == ["--dry-run", *flags]
        assert kwargs["cwd"] == ENTRY.parents[3] and not kwargs.get("shell")
        return subprocess.CompletedProcess(argv, 0, "简报\n⚠️ 数据陈旧\n", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "brief", kind])
    assert runpy.run_path(str(ENTRY))["main"]() == 0
    assert json.loads(capsys.readouterr().out) == dict(kind=kind, mode="cached", text="简报\n⚠️ 数据陈旧")


def test_cached_etf_without_any_client(tmp_path, monkeypatch):
    preview = runpy.run_path(str(ENTRY))["preview_brief"]
    monkeypatch.setitem(preview.__globals__, "ROOT", tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("缓存预览不应启动采集"))
    with pytest.raises(ValueError, match="尚无本地"):
        preview("etf-intraday")
    path = tmp_path / "data/cache/intraday_brief_latest.md"
    path.parent.mkdir(parents=True)
    path.write_text("昨日快照", encoding="utf-8")
    assert preview("etf-intraday")["text"] == "昨日快照"
    with pytest.raises(ValueError):
        preview("nasdaq-daily", live=True)


def test_error_and_market_closed_are_different(monkeypatch):
    preview = runpy.run_path(str(ENTRY))["preview_brief"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, "", ""))
    assert preview("etf-intraday", live=True)["skipped"]
    assert preview("nasdaq-intraday", live=True)["error"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, "缺少行情", ""))
    assert preview("nasdaq-intraday")["text"] == "缺少行情"
