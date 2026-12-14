"""离线检查轮动页参数变化和 Streamlit 重绘。"""
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
from streamlit.testing.v1 import AppTest

from strategy import rotation


def test_rotation_cache_and_saved_signal(monkeypatch, tmp_path):
    cfg = {"rotation": {"topn": 4, "bias_max": 0.20, "universe": str(tmp_path / "pool.yaml")}}
    daily = [0.01, -0.30, 0.04, -0.01]
    backtest = Mock(return_value={"daily_ret": daily, "bench_daily": daily,
                                  "dates": pd.date_range("2025-01-01", periods=len(daily))})
    monkeypatch.setattr("common.load_config", lambda: cfg)
    monkeypatch.setattr(rotation, "backtest_rotation", backtest)
    monkeypatch.setattr(rotation, "signal_to_markdown", lambda sig: sig["date"])

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/app.py"), default_timeout=15)
    app.session_state["nav_choice"] = "🧪 自研模型"
    app.session_state["model_sub"] = "🔁 轮动策略"
    app.session_state["rot_sig"] = {"date": "2025-01-05"}
    app.run()
    assert not app.exception
    assert app.markdown[-1].value == "2025-01-05"
    assert app.metric[0].value == "50%"

    app.slider[1].set_value(0.12).run()
    assert app.metric[0].value == "40%"
    assert backtest.call_count == 1

    app.slider[0].set_value(6).run()
    assert backtest.call_args.kwargs["topn"] == 6
    app.slider[2].set_value(0.12).run()
    assert backtest.call_args.kwargs["bias_max"] == 0.12
    assert backtest.call_count == 3

    cfg["rotation"]["universe"] = str(tmp_path / "other.yaml")
    app.run()
    assert backtest.call_count == 4
    assert not app.exception
