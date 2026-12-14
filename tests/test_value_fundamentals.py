"""只使用临时文件和模拟的东方财富应答。"""
from unittest.mock import Mock

import pandas as pd
import pytest

from collector import value_fundamentals as reports


def _response(**changes):
    row = dict(SECURITY_CODE="000001", REPORTDATE="2023-12-31 00:00:00",
               NOTICE_DATE="2024-03-14", UPDATE_DATE="2025-03-15",
               BASIC_EPS=2.01, BPS=10.8, WEIGHTAVG_ROE=10.45, MGJYXJJE=-0.5)
    row.update(changes)
    response = Mock()
    response.json.return_value = {"success": True, "result": {"pages": 1, "data": [row]}}
    return response


def test_revision_date_and_cache_history(tmp_path, monkeypatch):
    get = Mock(side_effect=[_response(), _response(), _response(UPDATE_DATE="2025-05-01", BASIC_EPS=1.32)])
    monkeypatch.setattr(reports.requests, "get", get)
    for _ in range(3):
        result = reports.refresh_reports(tmp_path, [2023], ["SZ000001"])
        assert result["ok"] and result["rows"] == 1
    assert "2023-12-31" in get.call_args.kwargs["params"]["filter"]
    assert '"000001"' in get.call_args.kwargs["params"]["filter"]
    data = reports.load_reports(tmp_path)
    assert list(data) == reports.COLUMNS
    assert data["code"].tolist() == ["000001", "000001"]
    assert data["roe"].tolist() == pytest.approx([0.1045, 0.1045])
    assert data["ocfps"].tolist() == [-0.5, -0.5]
    assert data.loc[data.published < "2025-03-15"].empty
    assert data.loc[data.published < "2025-05-01", "eps"].tolist() == [2.01]
    assert data.loc[data.published < "2025-05-02", "eps"].tolist() == [2.01, 1.32]
    assert "回填" in data.iloc[0].source and "首次披露" in result["warning"]


def test_failure_or_conflicting_revision_cannot_replace_history(tmp_path, monkeypatch):
    get = Mock(side_effect=[_response(), TimeoutError("timeout"), _response(BASIC_EPS=0.5),
                            _response(REPORTDATE="2022-12-31")])
    monkeypatch.setattr(reports.requests, "get", get)
    opts = tmp_path, [2023], ["000001"]
    reports.refresh_reports(*opts)
    path = next(tmp_path.glob("*.parquet"))
    original = path.read_bytes()
    for _ in range(3):
        result = reports.refresh_reports(*opts)
        assert not result["ok"] and "2023" in result["failed"]
        assert path.read_bytes() == original


def test_csv_units_negative_values_and_invalid_disclosures(tmp_path):
    assert reports.load_reports(tmp_path).empty
    (tmp_path / "manual.csv").write_text(
        "股票代码,报告期,公告日期,更新日期,每股收益,每股净资产,净资产收益率,每股经营现金流量\n"
        "1,20231231,2024年3月15日,20240312,(0.26),１２．０,－４．５％,1.5元/股\n"
        "2,20230930,20231025,,0.3,1,12,0.2\n"
        "3,20231231,,,0.3,1,12,0.2\n"
        "4,20231231,20240315,,--,1,12,0.2\n"
        "5,20231231,20230315,,1,1,12,0.2\n"
        "6,20231231,20240315,2024,1,1,12,0.2\n"
        "7,20231231,20240315,,1,1,12,0.2\n", encoding="utf-8-sig")
    with pytest.warns(UserWarning, match="跳过 5 行"):
        data = reports.load_reports(tmp_path)
    assert data["code"].tolist() == ["000001", "000007"]
    row = data.iloc[0]
    assert row.published == pd.Timestamp("2024-03-15")
    assert (row.eps, row.bps, row.roe, row.ocfps) == pytest.approx((-0.26, 12, -0.045, 1.5))
    assert data.iloc[1].roe == pytest.approx(0.12)


def test_manual_original_version_before_latest_fill(tmp_path, monkeypatch):
    monkeypatch.setattr(reports.requests, "get", Mock(return_value=_response()))
    result = reports.refresh_reports(tmp_path, [2023], ["000001", "000002"])
    assert not result["ok"] and result["missing"] == {"2023": ["000002"]}
    (tmp_path / "filing.csv").write_text(
        "code,period,published,eps,bps,roe,ocfps,source\n"
        "000001.SZ,2023-12-31,2024-03-14,2.10,10.8,0.14,2.4,原始年报\n", encoding="utf-8")
    data = reports.load_reports(tmp_path)
    assert data["eps"].tolist() == [2.1, 2.01]
    assert data.iloc[0].roe == pytest.approx(0.14)
    assert data.iloc[0].source == "原始年报"


def test_undated_reports_and_partial_file_are_not_published(tmp_path, monkeypatch):
    get = Mock(side_effect=[_response(NOTICE_DATE=None, UPDATE_DATE=None), _response()])
    monkeypatch.setattr(reports.requests, "get", get)
    opts = tmp_path, [2023], ["000001"]
    with pytest.warns(UserWarning, match="跳过 1 行"):
        assert not reports.refresh_reports(*opts)["ok"]
    assert reports.load_reports(tmp_path).empty

    def broken_write(frame, path, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_write)
    assert reports.refresh_reports(*opts)["failed"] == {"2023": "disk full"}
    assert list(tmp_path.iterdir()) == []
