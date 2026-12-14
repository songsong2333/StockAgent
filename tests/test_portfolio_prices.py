"""组合行情层的离线检验。"""
import numpy as np
import pandas as pd
import pytest

from collector import portfolio_prices as prices


def _bars(values):
    return pd.DataFrame({
        "date": pd.date_range("2024-02-01", periods=len(values), freq="B"),
        "open": values, "high": values, "low": values, "close": values,
    })


def _etf():
    # 先一拆二，继而每份派 0.1 元。初始一份对应的累计现金为 0.2 元。
    return _bars([4, 2, 1.9, 2.09]), pd.DataFrame({
        "d": ["2024-02-05", "2024-02-02", "1900-01-01"],
        "f": [1, 1, 1], "s": [2, 2, 1], "u": [0.2, 0, 0],
    })


def test_etf_split_cash_reinvestment_and_no_lookahead(tmp_path, monkeypatch):
    raw, events = _etf()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events))
    status = prices.refresh_prices(tmp_path, ["515180"], [], "2024-02-01", "2024-02-06")
    assert status["ok"] and status["updated"]["515180"]["rows"] == 4
    bars = prices.load_prices(tmp_path, ["515180"])["515180"]
    assert bars.attrs["basis"] == "total_return"
    assert bars["raw_close"].tolist() == bars["raw_open"].tolist() == [4, 2, 1.9, 2.09]
    np.testing.assert_allclose(bars["close"], [4, 4, 4, 4.4])
    np.testing.assert_allclose(bars["cash_dividend"], [0, 0, 0.1, 0])
    assert bars["split_ratio"].tolist() == [1, 2, 1, 1]
    short = prices._adjust(raw, events.iloc[1:], "515180", bars.date.min(), bars.date.iloc[1])
    pd.testing.assert_frame_equal(short, bars.iloc[:2])


def test_stock_prices_and_factor_dates(tmp_path, monkeypatch):
    def download(symbol):
        assert symbol == "sz000001"
        return _bars([10, 5, 5.5]), pd.DataFrame({"d": ["1900-01-01", "2024-02-02"], "f": [1, 2]})

    monkeypatch.setattr(prices, "_download", download)
    assert prices.refresh_prices(tmp_path, [], ["000001"], "2024-01-01", "2024-02-02")["ok"]
    bars = prices.load_prices(tmp_path, ["000001"])["000001"]
    assert bars.attrs["basis"] == "hfq"
    assert bars["raw_close"].tolist() == [10, 5]
    assert bars["close"].tolist() == [10, 10]
    assert bars["adj_factor"].tolist() == [1, 2]


def test_rejects_missing_factor_or_unadjusted_crash(tmp_path, monkeypatch):
    raw, events = _etf()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events.iloc[:2]))
    assert not prices.refresh_prices(tmp_path, ["515180"], [], "2024-01-01", "2024-03-01")["ok"]
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events.iloc[2:]))
    assert not prices.refresh_prices(tmp_path, ["515180"], [], "2024-01-01", "2024-03-01")["ok"]
    assert not list(tmp_path.iterdir())


def test_refresh_protects_history_and_is_atomic(tmp_path, monkeypatch):
    raw, events = _etf()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events))
    args = (tmp_path, ["515180"], [], "2024-01-01", "2024-03-01")
    assert prices.refresh_prices(*args)["ok"]
    path = tmp_path / "515180.parquet"
    original = path.read_bytes()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw.iloc[:-1], events))
    assert "515180" in prices.refresh_prices(*args)["failed"]
    assert path.read_bytes() == original

    def fail(*args, **kwargs):
        raise OSError("storage error")

    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events))
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    assert not prices.refresh_prices(*args)["ok"]
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_manual_import_does_not_fabricate_raw_price(tmp_path, monkeypatch):
    _bars([2.2, 2.7]).assign(source="manual", basis="qfq").to_csv(tmp_path / "000001.csv", index=False)
    loaded = prices.load_prices(tmp_path, ["000001", "510300"])
    assert list(loaded) == ["000001"]
    assert loaded["000001"].attrs == {"source": "manual", "basis": "qfq"}
    assert "raw_close" not in loaded["000001"]
    monkeypatch.setattr(prices, "_download", lambda symbol: pytest.fail("不得覆盖手工文件"))
    assert not prices.refresh_prices(tmp_path, [], ["000001"], "2024-01-01", "2024-03-01")["ok"]
    _bars([2.2]).to_parquet(tmp_path / "000001.parquet")
    with pytest.raises(ValueError, match="两份"):
        prices.load_prices(tmp_path, ["000001"])


@pytest.mark.parametrize("changes", [
    {"close": [np.nan, 2]}, {"low": [3, 1]}, {"date": ["2024-02-01", "2024-02-01"]},
    {"open": [0, 2]}, {"code": ["510300", "000001"]}, {"source": ["index", "index"]},
    {"volume": [42, -1]}, {"close": [float("inf"), 2]},
])
def test_rejects_invalid_files(tmp_path, changes):
    _bars([2, 2]).assign(**changes).to_parquet(tmp_path / "510300.parquet")
    with pytest.raises(ValueError):
        prices.load_prices(tmp_path, ["510300"])


def test_rejects_index_proxy_and_path_traversal(tmp_path):
    _bars([4020, 4090]).to_parquet(tmp_path / "510300.parquet")
    with pytest.raises(ValueError, match="指数代理"):
        prices.load_prices(tmp_path, ["510300"])
    with pytest.raises(ValueError, match="无效证券代码"):
        prices.load_prices(tmp_path, ["../../000001"])


def test_rejects_explicit_proxy_even_at_plausible_prices(tmp_path):
    synthetic = _bars([1.2, 1.3])
    synthetic.attrs = {"is_proxy": True, "basis": "total_return"}
    synthetic.to_parquet(tmp_path / "515180.parquet")
    synthetic.assign(is_proxy=["false", "true"]).to_csv(tmp_path / "510300.csv", index=False)
    for code in ("510300", "515180"):
        with pytest.raises(ValueError, match="指数代理"):
            prices.load_prices(tmp_path, [code])


def test_stock_adjustment_checks_ex_date_reference():
    raw = _bars([10, 5]).assign(prevclose=[np.nan, 5.0])
    factors = pd.DataFrame({"d": ["1900-01-01", "2024-02-02"], "f": [1, 2]})
    bars = prices._adjust(raw, factors, "600519", raw.date.min(), raw.date.max())
    assert bars.close.tolist() == [10, 10]
    with pytest.raises(ValueError, match="除权参考价"):
        prices._adjust(raw, factors.iloc[:1], "600519", raw.date.min(), raw.date.max())


def test_adjust_only_checks_prices_inside_requested_window():
    raw = _bars([6.06, 10., 11.])
    raw.loc[0, "high"] = 6.0
    factors = pd.DataFrame({"d": ["1900-01-01"], "f": [1.]})
    bars = prices._adjust(raw, factors, "600690", raw.date.iloc[1], raw.date.iloc[2])
    assert bars.close.tolist() == [10., 11.]
    with pytest.raises(ValueError, match="最高最低价"):
        prices._adjust(raw, factors, "600690", raw.date.iloc[0], raw.date.iloc[2])


def test_offline_download_checks_response_identity(monkeypatch):
    from unittest.mock import Mock
    import py_mini_racer

    js = Mock()
    js.call.return_value = [{"date": "2024-02-01", "open": 4, "close": 4, "high": 4, "low": 4}]
    monkeypatch.setattr(py_mini_racer, "MiniRacer", lambda: js)
    raw = Mock(text='var KLC_KL_sh515180="packed";')
    events = Mock(text='var sh510300hfq={"total":1,"data":[{"d":"1900-01-01","f":1,"s":1,"u":0}]}')
    get = Mock(side_effect=[raw, events])
    monkeypatch.setattr(prices.requests, "get", get)
    with pytest.raises(ValueError, match="标的与请求不符"):
        prices._download("sh515180")
    js.call.assert_called_once_with("d", "packed")
    assert all(call.kwargs["timeout"] > 0 for call in get.call_args_list)


def _zero_volume_etf():
    raw, events = _etf()
    raw["volume"] = [0, 0, 0, 500]
    raw["high"] += [0., .04, .05, .02]
    raw["low"] -= [0., .02, .04, .03]
    rows = [["2024-02-02", "2", "2", "2.04", "1.98", "32.000"],
            ["2024-02-05", "1.90", "1.90", "1.95", "1.86", "41.000"]]
    return raw, events, rows


def test_verify_volume_only_with_same_unadjusted_prices_and_reuse(tmp_path, monkeypatch):
    from unittest.mock import Mock
    raw, events, rows = _zero_volume_etf()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events))
    response = Mock()
    response.json.return_value = {"code": 0, "data": {"sh515180": {"day": rows}}}
    get = Mock(return_value=response)
    monkeypatch.setattr(prices.requests, "get", get)
    args = (tmp_path, ["515180"], [], "2024-02-01", "2024-02-06")
    assert prices.refresh_prices(*args)["ok"]
    get.assert_called_once()
    assert get.call_args.kwargs["params"]["param"] == "sh515180,day,2024-01-01,2024-12-31,500,"
    monkeypatch.setattr(prices.requests, "get", lambda *a, **kw: pytest.fail("应复用已核验量"))
    bars = prices.load_prices(tmp_path, ["515180"])["515180"]
    assert bars.attrs["source"] == prices._SOURCE
    assert bars.volume.tolist() == [0, 3200, 4100, 500]
    np.testing.assert_allclose(bars.tencent_lots, [np.nan, 32, 41, np.nan])
    assert raw.volume.tolist() == [0, 0, 0, 500]
    assert prices.refresh_prices(*args)["ok"]
    pd.testing.assert_frame_equal(bars, prices.load_prices(tmp_path, ["515180"])["515180"])

    # 原始价格变化后不能复用。核验失败须保留原文件。
    raw.loc[1, "high"] += .01
    monkeypatch.setattr(prices.requests, "get", get)
    assert "OHLC" in prices.refresh_prices(*args)["failed"]["515180"]
    assert get.call_count == 2
    pd.testing.assert_frame_equal(bars, prices.load_prices(tmp_path, ["515180"])["515180"])


@pytest.mark.parametrize("issue", ["missing", "duplicate", "wrong_symbol", "price", "zero", "nan", "offline"])
def test_invalid_secondary_data_never_writes_a_partial_repair(tmp_path, monkeypatch, issue):
    from unittest.mock import Mock
    raw, events, rows = _zero_volume_etf()
    monkeypatch.setattr(prices, "_download", lambda symbol: (raw, events))
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows.append(rows[-1])
    elif issue == "price":
        rows[-1][2] = "1.901"
    elif issue in ("zero", "nan"):
        rows[-1][5] = "0" if issue == "zero" else "nan"
    symbol = "sz159941" if issue == "wrong_symbol" else "sh515180"
    response = Mock()
    response.json.return_value = {"code": 0, "data": {symbol: {"day": rows}}}
    get = Mock(return_value=response, side_effect=TimeoutError if issue == "offline" else None)
    monkeypatch.setattr(prices.requests, "get", get)
    status = prices.refresh_prices(tmp_path, ["515180"], [], "2024-02-01", "2024-02-06")
    assert not status["ok"] and "515180" in status["failed"]
    assert not list(tmp_path.iterdir())


def test_no_tencent_query_for_stocks_or_flat_etf_bars(tmp_path, monkeypatch):
    bars = _bars([1., 1.01]).assign(volume=0)
    evt = pd.DataFrame({"d": ["1900-01-01"], "f": [1], "s": [1], "u": [0]})
    def download(symbol):
        return (bars.assign(high=1.1) if symbol == "sh600519" else bars, evt)
    monkeypatch.setattr(prices, "_download", download)
    monkeypatch.setattr(prices.requests, "get", lambda *a, **kw: pytest.fail("非适用时机"))
    assert prices.refresh_prices(tmp_path, ["515180"], ["600519"], "2024-02-01", "2024-02-02")["ok"]
    cached = prices.load_prices(tmp_path, ["515180", "600519"])
    assert all(df.volume.eq(0).all() for df in cached.values())
    assert "tencent_lots" not in cached["600519"]


def test_corrupt_cached_lots_fail_closed(tmp_path):
    _bars([1.5]).assign(high=1.6, volume=2100, tencent_lots=22).to_parquet(tmp_path / "515180.parquet")
    with pytest.raises(ValueError, match="手数"):
        prices.load_prices(tmp_path, ["515180"])
