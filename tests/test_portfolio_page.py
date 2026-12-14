"""只读组合页的离线 Streamlit 回归测试。"""
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


def _render(monkeypatch, report):
    fake = ModuleType("agent.portfolio")
    fake.latest_report = Mock(side_effect=[report])
    monkeypatch.setitem(sys.modules, "agent.portfolio", fake)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/app.py"), default_timeout=15)
    app.session_state["nav_choice"] = "🧭 组合研究"
    app.run()
    assert not app.exception
    fake.latest_report.assert_called_once_with()
    assert app.code[-1].value == "python scripts/run_portfolio.py --refresh"
    assert not app.main.button
    return app


@pytest.mark.parametrize("report", [None, OSError("读取失败"), ValueError("数据格式错误")])
def test_missing_or_unreadable(monkeypatch, report):
    app = _render(monkeypatch, report)
    assert app.info if report is None else app.error
    assert not app.metric


def test_no_substitution_for_missing_baseline(monkeypatch):
    app = _render(monkeypatch, {
        "as_of": "2021-01-01", "target_cagr": .10,
        "metrics": {"full": {"cagr": .20}, "oos": {"cagr": .16}, "baseline": None},
        "warnings": ["数据有缺口"],
    })
    assert "过期" in app.warning[0].value and app.warning[1].value == "数据有缺口"
    assert app.metric[0].value == "—" and app.metric[1].value == "10.00%"
    assert "样本外数据不足" in app.info[0].value


def test_portfolio_evidence_and_dates(monkeypatch):
    today = str(pd.Timestamp.now(tz="Asia/Shanghai").date())
    metrics = dict(start="2022-01-01", end=today, years=4, cagr=.08, max_dd=-.12,
                   total_return=.36, turnover=3.5, fees=1240, trades=37)
    app = _render(monkeypatch, {
        "as_of": today, "requested_as_of": today, "value_date": "2024-04-01",
        "verdict": "样本外年化低于目标", "target_cagr": .10, "max_drawdown": .15,
        "experiment": {"verdict": "候选年化超过目标", "decision": "证据不足，保留主方案"},
        "profile": "B",
        "metrics": {"full": dict(metrics, cagr=.14), "baseline": metrics, "benchmark": None,
                    "oos": dict(metrics, cagr=.13, max_dd=-.18, start="2022-01-02"),
                    "stress_baseline": dict(metrics, cagr=.07), "stress_oos": dict(metrics, cagr=.11),
                    "adaptive_full": dict(metrics, cagr=.17)},
        "annual": [dict(year=2022, baseline=-.03, adaptive=.01, benchmark=None)],
        "curve": [{"date": "2021-01-01", "portfolio": 1., "benchmark": 1., "baseline": 1.},
                  {"date": today, "portfolio": 1.36, "benchmark": 1.12, "baseline": 1.10}],
        "allocations": [dict(code="000001", name="样例", weight=.12, sleeve="value")],
        "value": [dict(code="000001", selected=True, roe=.18), dict(code="000002", selected=False)],
        "swing": [dict(code="512001", state="missing", weight=0)],
        "decisions": [dict(date="2022-01-01", profile="A"), dict(date="2023-01-01", profile="B")],
    })
    assert not app.warning
    assert [m.value for m in app.metric] == ["8.00%", "10.00%", "-12.00%", "15.00%"]
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert [trace["name"] for trace in chart["data"]] == ["主方案 · 固定配置", "实验候选 · 滚动调权", "市场基准"]
    assert chart["layout"]["shapes"][0]["x0"] == "2022-01-01"
    assert any("B" in c.value and "13.00%" in c.value for c in app.caption)
    assert {"样本外年化低于目标", "候选年化超过目标", "证据不足，保留主方案"} <= {m.value for m in app.markdown}
    assert any("2024-04-01" in c.value for c in app.caption)
    table, annual, allocations, value, swing, history = [d.value for d in app.dataframe]
    assert table["评估对象"].tolist() == ["主方案 · 样本外", "实验候选 · 样本外", "主方案 · 双倍费用",
                                       "实验候选 · 双倍费用", "主方案 · 全区间", "实验候选 · 全区间"]
    assert table["年化收益"].tolist() == ["8.00%", "13.00%", "7.00%", "11.00%", "14.00%", "17.00%"]
    assert annual.iloc[0].tolist() == [2022, "-3.00%", "1.00%", "—"]
    assert table["费用及滑点（元）"].iloc[1] == "1,240.00"
    assert allocations["代码"].iloc[0] == "000001" and allocations["策略"].iloc[0] == "长期价值"
    assert list(value["ROE 中位数"]) == ["18.00%", "—"]
    assert swing["信号"].iloc[0] == "缺数据"
    assert list(history["方案"]) == ["B", "A"]


def _forward_sample(locked_sessions=1):
    sample = dict(equity=10100., cash=2100., drawdown=-.02, positions=[
        dict(code="000001", value=8000., weight=8000 / 10100)], pending=["515180"],
        last_fills=[dict(date="2026-01-05", code="000001", side="buy", raw_open=10.,
                         amount=8000., cost=13.)])
    return dict(start="2025-12-31", locked_through="2026-01-05", locked_sessions=locked_sessions,
                observations=2, sessions=4, accounts={"baseline": sample},
                baseline=dict(end="2026-01-05", total_return=.01, max_dd=-.03, years=.01, cagr=42.))


def test_forward_first_day_and_legacy_hide_unlocked_results(monkeypatch):
    from live.portfolio_brief import _forward_lines
    for forward in (_forward_sample(0), {"baseline": {"total_return": 42.}, "sessions": 5},
                    dict(_forward_sample(), locked_through="2026-01-04")):
        app = _render(monkeypatch, {"as_of": "2026-01-05", "forward": forward})
        assert any("暂无前瞻收益" in c.value for c in app.caption)
        assert all("累计收益" not in frame.value for frame in app.dataframe)
        assert "暂无前瞻收益" in "".join(_forward_lines(forward))
        assert "累计收益" not in "".join(_forward_lines(forward))


def test_forward_only_displays_locked_stats_and_positions(monkeypatch):
    from live.portfolio_brief import _forward_lines
    forward = dict(_forward_sample(), pending_reason="次日数据未齐", revisions=["2026-01-02"])
    app = _render(monkeypatch, {"as_of": "2026-01-07", "forward": forward, "allocations": [
        dict(code="000001", name="样例", weight=.10, sleeve="value")]})
    assert any("2026-01-05" in c.value and "已结算 1 个" in c.value for c in app.caption)
    assert any("2026-01-02" in w.value for w in app.warning)
    assert any("次日数据未齐" in w.value for w in app.warning)
    account, holdings, fills, targets = [d.value for d in app.dataframe]
    assert account.iloc[0].tolist() == ["固定配置", "10,100.00", "2,100.00", "1.00%", "-3.00%", "-2.00%"]
    assert holdings.iloc[0]["模拟持仓占比"] == "79.21%" and targets.iloc[0]["组合权重"] == "10.00%"
    assert fills.iloc[0]["模拟方向"] == "买入"
    text = "".join(_forward_lines(forward))
    assert all(x in text for x in ["累计收益 1.00%", "最大回撤 -3.00%", "79.21%", "次日数据未齐", "515180"])
    assert "年化" not in text

    forward["start"] = "2024-12-31"
    forward["baseline"].update(years=1.01, cagr=.0099)
    annual = _render(monkeypatch, {"as_of": "2026-01-07", "forward": forward})
    assert annual.dataframe[0].value.iloc[0]["年化收益"] == "0.99%"
    assert "年化 0.99%" in "".join(_forward_lines(forward))
