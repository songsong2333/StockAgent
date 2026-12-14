"""用合成行情和临时文件验证采集、日历与 qlib 转换。"""
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from collector import aux_collector, daily_collector, etf_collector, index_collector, stock_pool, store
from scripts import init_history


def test_stock_source_fallback(monkeypatch):
    sina = Mock(side_effect=[TimeoutError(), pd.DataFrame()])
    eastmoney = Mock(return_value=pd.DataFrame({
        "日期": ["2025-01-03", "2025-01-02", "2025-01-02"],
        "收盘": ["4.2", "4", "4"], "开盘": ["4.1", "3", "3"], "备注": [""] * 3,
    }))
    monkeypatch.setattr(daily_collector.ak, "stock_zh_a_daily", sina)
    monkeypatch.setattr(daily_collector.ak, "stock_zh_a_hist", eastmoney)
    bars = daily_collector.fetch_daily("000001", "2025-01-02", "2025-01-03", sleep=0)
    assert sina.call_count == 2 and sina.call_args.kwargs["symbol"] == "sz000001"
    eastmoney.assert_called_once_with(symbol="000001", period="daily", start_date="20250102",
                                      end_date="20250103", adjust="qfq")
    assert list(bars) == ["date", "open", "close"]
    assert bars["close"].tolist() == [4.0, 4.2]


@pytest.mark.parametrize("module, update, fetch, code", [
    (daily_collector, "update_one", "fetch_daily", "SZ000001"),
    (etf_collector, "update_one", "fetch_etf", "510300"),
    (index_collector, "update_index", "fetch_index", "SH000300"),
])
def test_incremental_cache(monkeypatch, tmp_path, module, update, fetch, code):
    def bars(days):
        return pd.DataFrame({"date": pd.to_datetime(days), "close": 1.5})

    source = Mock(side_effect=[pd.DataFrame(), bars(["2025-01-02"]), pd.DataFrame(),
                               bars(["2025-01-03", "2025-01-02"])])
    monkeypatch.setattr(module, fetch, source)
    path = tmp_path / f"{code}.parquet"
    kwargs = {} if module is index_collector else {"adjust": "qfq"}

    def run():
        return getattr(module, update)(code, tmp_path, "2025-01-01", "2025-01-03",
                                       max_retries=1, sleep=0, **kwargs)

    assert not run() and not path.exists()
    assert run()
    with monkeypatch.context() as ctx:
        ctx.setattr(pd.DataFrame, "to_parquet", lambda *a, **kw: pytest.fail("不应重写缓存"))
        assert run()
    assert run() and run()
    assert [call.args[1] for call in source.call_args_list] == [
        "2025-01-01", "2025-01-01", "2025-01-03", "2025-01-03"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), bars(["2025-01-02", "2025-01-03"]))


def test_etf_pool_read_once_and_keeps_order(monkeypatch, tmp_path):
    pool = tmp_path / "pool.yaml"
    pool.write_text("benchmark_etf: '510300'\nbroad: [{code: 510300, index: sh000300}]\n"
                    "sector: [{code: 159755}]\nseasonal: [{code: 512400, index: sz399395}]\n")
    cfg = {"etf": {"pool_file": pool}, "paths": {"etf_dir": tmp_path},
           "collector": {"start_date": "2025-01-01", "max_retries": 1, "request_sleep": 0}}
    load = Mock(wraps=etf_collector.load_etf_pool)
    update = Mock(return_value=True)
    monkeypatch.setattr(etf_collector, "load_etf_pool", load)
    monkeypatch.setattr(etf_collector, "update_one", update)
    assert etf_collector.update_all(cfg) == (3, [])
    load.assert_called_once()
    assert [(c.args[0], c.kwargs["index_code"]) for c in update.call_args_list] == [
        ("510300", "sh000300"), ("159755", None), ("512400", "sz399395")]


@pytest.mark.parametrize("now, expected", [
    ("2025-01-03 15:59", "2025-01-02"), ("2025-01-03 16:00", "2025-01-03"),
    ("2025-01-04 08:00", "2025-01-03"), ("2025-01-05 17:00", "2025-01-03"),
])
def test_latest_closed_trade_date(monkeypatch, now, expected):
    monkeypatch.setattr(aux_collector, "get_trade_dates", lambda **kw: ["2025-01-02", "2025-01-03"])
    assert aux_collector.latest_closed_trade_date(pd.Timestamp(now)) == expected


def test_offline_dump_includes_benchmark_and_aligns_features(tmp_path, monkeypatch):
    out = tmp_path / "qlib"
    cfg = {"paths": {"raw_dir": tmp_path}, "qlib": {"provider_uri": out},
           "backtest": {"benchmark": "SH000905"}, "collector": {}}
    dates = pd.date_range("2025-01-01", periods=4)
    pd.DataFrame({"date": dates, "close": 10}).to_parquet(tmp_path / "SH000905.parquet")
    pd.DataFrame({"date": dates[[3, 1]], "close": [4, 2]}).to_parquet(tmp_path / "SZ000001.parquet")
    pd.DataFrame({"date": dates, "open": 3}).to_parquet(tmp_path / "SH600000.parquet")
    monkeypatch.setattr(stock_pool, "get_stock_pool", lambda cfg: pytest.fail("离线转换不应获取股票池"))
    monkeypatch.setattr(init_history, "load_config", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["init_history.py", "--skip-collect"])
    init_history.main()
    instruments = out / "instruments/all.txt"
    assert "SH600000" in instruments.read_text()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--symbols", "000001"])
    init_history.main()
    assert instruments.read_text().splitlines() == [
        "SH000905\t2025-01-01\t2025-01-04", "SZ000001\t2025-01-02\t2025-01-04"]
    assert (out / "calendars/day.txt").read_text().splitlines() == list(dates.strftime("%Y-%m-%d"))
    values = np.fromfile(out / "features/sz000001/close.day.bin", dtype="<f4")
    np.testing.assert_equal(values, [1, 2, np.nan, 4])


def test_cycle_panel_uses_shared_registry(tmp_path):
    registry = tmp_path / "alt.yaml"
    registry.write_text("hk: [{id: '09988', name: HK}]\nmacro: [{id: cpi, name: CPI}]\n")
    cfg = {"cycle": {"alt_file": registry}, "paths": {"hk_dir": tmp_path / "hk", "store_dir": tmp_path}}
    (tmp_path / "hk").mkdir()
    dates = ["2025-01-02", "2025-01-31", "2025-02-05"]
    pd.DataFrame({"date": dates, "close": [3, 4, 5]}).to_parquet(tmp_path / "hk/09988.parquet")
    pd.DataFrame({"date": dates, "value": [5, 6, 7]}).to_parquet(tmp_path / "cpi.parquet")
    panel, names, meta = store.universe_panel(cfg, ["hk", "macro"])
    assert names == {"09988": "HK", "cpi": "CPI"}
    assert panel.to_dict("list") == {"09988": [4, 5], "cpi": [6, 7]}
    assert meta["09988"]["kind"] == "price"
    assert meta["cpi"] == {"category": "macro", "kind": "rate", "n_obs": 3, "inception": dates[0]}
