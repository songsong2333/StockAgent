"""加仓/减仓建议的口径测试: 新鲜度、动作分类、波段差距算术。

重点防的是「把几十天前的旧变化报成今日动作」—— 这类陈旧会被用户当成今天的指令。
"""
import pandas as pd
import pytest

from live import research_advice as advice


def _table(rows, columns=("A", "B")):
    frame = pd.DataFrame(rows, columns=list(columns),
                         index=pd.bdate_range("2026-01-05", periods=len(rows)))
    frame.index.name = "date"
    return frame


def _report(**extra):
    report = {"as_of": "2026-01-09", "value_date": "2025-10-09", "decisions": [],
              "allocations": [{"code": "A", "name": "甲"}, {"code": "B", "name": "乙"}],
              "swing": [], "config": {"swing": {"er_min": 0.30}, "capital": 1000000},
              "problems": []}
    report.update(extra)
    return report


def test_fresh_change_is_reported_as_today():
    # 最后一天 A 由 0.2 变 0.3
    frame = _table([[0.20, 0.20], [0.20, 0.20], [0.30, 0.20]])
    delta = advice.target_delta(frame, "2026-01-07")
    assert delta["unchanged_sessions"] == 0
    assert [m["action"] for m in delta["moves"]] == ["加仓"]
    assert advice.is_fresh(delta)
    assert "加仓A" in advice.render_title(delta)


def test_old_change_is_not_reported_as_today():
    # 变化发生在倒数第三天, 之后两天没动 → 只能说"历史动作"
    frame = _table([[0.20, 0.20], [0.30, 0.20], [0.30, 0.20], [0.30, 0.20]])
    delta = advice.target_delta(frame, "2026-01-08")
    assert delta["changed_on"] == "2026-01-06"
    assert delta["unchanged_sessions"] == 2
    assert not advice.is_fresh(delta)
    assert "无调仓" in advice.render_title(delta)


def test_no_change_ever_keeps_unchanged_none():
    frame = _table([[0.20, 0.20], [0.20, 0.20]])
    delta = advice.target_delta(frame)
    assert delta["moves"] == [] and delta["changed_on"] is None
    assert not advice.is_fresh(delta)


@pytest.mark.parametrize("old,new,action", [
    (0.0, 0.06, "新进"), (0.20, 0.0, "清仓"), (0.06, 0.12, "加仓"), (0.12, 0.06, "减仓")])
def test_action_classification(old, new, action):
    frame = _table([[old, 0.0], [new, 0.0]])
    delta = advice.target_delta(frame)
    assert len(delta["moves"]) == 1
    assert delta["moves"][0]["action"] == action
    assert delta["moves"][0]["delta"] == pytest.approx(new - old)


def test_swing_gap_arithmetic():
    row = {"code": "518880", "name": "黄金", "close": 100.0, "prior_high": 110.0,
           "ma_fast": 99.0, "ma_slow": 105.0, "er": 0.10, "weight": 0.0}
    gap = advice.swing_gap(row, 0.30)
    assert gap["break_gap"] == pytest.approx(0.10)
    assert gap["er_gap"] == pytest.approx(0.20)
    assert gap["trend_ok"] is False and gap["holding"] is False
    held = advice.swing_gap({**row, "weight": 0.2, "ma_fast": 106.0}, 0.30)
    assert held["holding"] is True and held["trend_ok"] is True


def test_render_flags_history_and_cash():
    frame = _table([[0.20, 0.20], [0.30, 0.20], [0.30, 0.20]])
    delta = advice.target_delta(frame, "2026-01-07")
    body = advice.render(_report(), delta, [], [], 1000000.0, 0.30)
    assert "今日动作：无调仓" in body
    assert "这是历史动作，不是今天发出的" in body
    assert "现金 50%" in body          # A 30% + B 20% → 现金 50%
    assert "不代表你的真实持仓" in body


def test_render_lists_action_when_fresh():
    frame = _table([[0.20, 0.20], [0.30, 0.20]])
    delta = advice.target_delta(frame)
    body = advice.render(_report(), delta, [], [], 1000000.0, 0.30)
    assert "今日动作：1 项" in body
    assert "加仓 A 20%→30%" in body
    assert "10.0 万元" in body


@pytest.mark.parametrize("blocked", [
    {"problems": ["行情不完整"]},
    {"forward": {"pending_reason": "等待核验"}},
    {"forward": {"conflict": True}},
])
def test_paused_report_never_sends_even_if_forced(blocked, monkeypatch):
    from scripts import run_research_advice as cli
    monkeypatch.setattr("sys.argv", ["advice", "--force"])
    monkeypatch.setattr(cli, "refresh", lambda skip: (_report(**blocked), None))
    monkeypatch.setattr(cli, "notify_wechat", lambda *a: pytest.fail("不应外发"))
    assert cli.main() == 2


def test_cached_advice_matches_published_run(tmp_path, monkeypatch):
    import json
    from agent import portfolio
    from scripts import run_research_advice as cli

    report = _report()
    monkeypatch.setattr(portfolio, "settings", lambda: {"directory": str(tmp_path)})
    monkeypatch.setattr(portfolio, "latest_report", lambda: report)
    for name, version in [("published", report), ("replay", _report(value_date="2025-10-10"))]:
        path = tmp_path / "runs" / f"2026-01-09-{name}"
        path.mkdir(parents=True)
        (path / "report.json").write_text(json.dumps(version), encoding="utf-8")
    cached, directory = cli.refresh(True)
    assert cached == report and directory.name == "2026-01-09-published"


@pytest.mark.parametrize("network_error", [True, False])
def test_serverchan_logs_never_include_sendkey(network_error, monkeypatch, caplog):
    from live import wechat_push

    def fake_post(url, **kwargs):
        if network_error:
            raise wechat_push.requests.ConnectionError(url)
        response = wechat_push.requests.Response()
        response.status_code = 400
        response._content = b'{"code": 999, "message": "test-private-key"}'
        return response

    monkeypatch.setattr(wechat_push.requests, "post", fake_post)
    assert not wechat_push.send_serverchan("test-private-key", "模拟", "测试")
    assert "test-private-key" not in caplog.text
