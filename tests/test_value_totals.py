"""合并年报总额。使用模拟 F10 报表，覆盖时间、币种、净利润归属及修订冲突。"""
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from collector import value_totals as totals


def _responses(**changes):
    base = dict(SECURITY_CODE="601225", REPORT_DATE="2020-12-31", REPORT_TYPE="年报",
                CURRENCY="CNY", NOTICE_DATE="2021-04-30", UPDATE_DATE="2022-04-28")
    income = dict(**base, NETPROFIT=19712868322.15, PARENT_NETPROFIT=14860107979.02,
                  MINORITY_INTEREST=4852760343.13)
    cash = dict(**base, NETCASH_OPERATE=21146536573.81, NETPROFIT=19712868322.15)
    cash["UPDATE_DATE"] = "2022-05-03"
    income.update(changes.get("income", {}))
    cash.update(changes.get("cash", {}))
    result = []
    for row in (income, cash):
        response = Mock()
        response.json.return_value = {"success": True, "result": {"pages": 1, "data": [row]}}
        result.append(response)
    return result


def _request(monkeypatch, directory, responses, codes=("601225",)):
    get = Mock(side_effect=responses)
    monkeypatch.setattr(totals.requests, "get", get)
    return totals.refresh_totals(directory, [2020], list(codes)), get


def test_total_units_and_latest_publication(monkeypatch, tmp_path):
    status, get = _request(monkeypatch, tmp_path, _responses(), codes=["SH601225", "000001"])
    assert status["missing"] == {"2020": ["000001"]} and not status["failed"]
    assert len(get.call_args_list) == 2
    assert {c.kwargs["params"]["reportName"] for c in get.call_args_list} == {
        "RPT_F10_FINANCE_GINCOME", "RPT_F10_FINANCE_GCASHFLOW"}
    for call in get.call_args_list:
        assert '2020-12-31' in call.kwargs["params"]["filter"]
        assert '"000001"' in call.kwargs["params"]["filter"]
    data = totals.load_totals(tmp_path)
    assert list(data) == totals.COLUMNS and len(data) == 1
    row = data.iloc[0]
    assert row.published == pd.Timestamp("2022-05-03")
    assert row.period == pd.Timestamp("2020-12-31")
    assert row.operating_cash == 21146536573.81
    assert row.net_profit == 19712868322.15 and row.parent_profit == 14860107979.02
    assert "回填" in row.source and "首次披露" in status["warning"]


@pytest.mark.parametrize("changed", [
    {"cash": {"NOTICE_DATE": None}}, {"income": {"UPDATE_DATE": "2021"}},
    {"cash": {"NOTICE_DATE": "2020-12-31"}}, {"income": {"REPORT_TYPE": "三季报"}},
    {"cash": {"REPORT_DATE": "2021-12-31"}}, {"income": {"CURRENCY": "USD"}},
    {"cash": {"NETCASH_OPERATE": "2万"}}, {"income": {"PARENT_NETPROFIT": None}},
    {"income": {"NETPROFIT": float("inf")}}, {"cash": {"NETPROFIT": 5.0}},
    {"income": {"MINORITY_INTEREST": 1}}, {"income": {"SECURITY_CODE": "000001"}},
])
def test_invalid_source_never_leaves_usable_totals(tmp_path, monkeypatch, changed):
    status, _ = _request(monkeypatch, tmp_path, _responses(**changed))
    assert "2020" in status["failed"]
    assert totals.load_totals(tmp_path).empty
    audit = json.loads((tmp_path / "totals-audit.json").read_text())
    assert audit["codes"] == ["601225"] and audit["years"] == [2020] and audit["failed"]


def test_history_correction_and_stale_conflict(tmp_path, monkeypatch):
    status, _ = _request(monkeypatch, tmp_path, _responses())
    assert status["ok"]
    _request(monkeypatch, tmp_path, _responses())
    assert len(totals.load_totals(tmp_path)) == 1
    correction = dict(UPDATE_DATE="2022-06-03", NETCASH_OPERATE=-50.)
    assert _request(monkeypatch, tmp_path, _responses(cash=correction))[0]["ok"]
    data = totals.load_totals(tmp_path)
    assert data.operating_cash.tolist() == [21146536573.81, -50.]
    path = tmp_path / "totals-2020.parquet"
    original = path.read_bytes()
    conflict = {**correction, "NETCASH_OPERATE": -42.}
    for responses in [_responses(cash=conflict), [TimeoutError("offline")], _responses(cash={"NETPROFIT": 0})]:
        status, _ = _request(monkeypatch, tmp_path, responses)
        assert status["rows"] == 0 and "2020" in status["failed"]
        assert path.read_bytes() == original
    assert "601225" in status["rejected"]["2020"] and "601225" in status["failed"]["2020"]


def test_atomic_write_and_optional_notes(monkeypatch, tmp_path):
    def fail(self, path, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    responses = _responses(cash={"NETPROFIT": None}, income={"MINORITY_INTEREST": None})
    status, _ = _request(monkeypatch, tmp_path, responses)
    assert status["failed"] == {"2020": "disk"}
    assert list(tmp_path.iterdir()) == [tmp_path / "totals-audit.json"]
