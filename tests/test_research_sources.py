"""公开研究目录的时间、来源和部分失败契约，无真实网络。"""
from datetime import datetime
import json
from unittest.mock import Mock

import pytest

from collector import research_sources as sources


UNIVERSE = {"600519": "贵州茅台", "159915": "创业板"}


def _report(**kw):
    data = dict(stockCode="600519", title="<em>贵州茅台</em> 年度点评", orgSName="甲证券",
                infoCode="AP202506011234567890", publishDate="2025-06-01 00:00:00.000",
                sRatingName="增持", emRatingName="买入")
    return {**data, **kw}


def _news(**kw):
    return {**dict(code="202506071234567890", showTime="2025-06-07 23:59:59",
                   title="年度股东大会", stockList=["1.600519"]), **kw}


def _mock(monkeypatch, *, stock=(), sectors=(), news=(), notices=()):
    def fetch(url, **params):
        if url == sources._REPORTS:
            items = stock if not params["qType"] else sectors
            return dict(data=list(items), pageNo=1, TotalPage=1)
        if url == sources._NOTICES:
            return {"data": {"list": list(notices), "total_hits": len(notices)}}
        assert url == sources._NEWS
        return {"data": {"fastNewsList": list(news)}}

    monkeypatch.setattr(sources, "_get", fetch)


def test_source_contract_and_date_filter(monkeypatch):
    company = dict(codes=[dict(stock_code="600519", short_name="贵州茅台")],
                   art_code="AN202506041234567891", notice_date="2025-06-04 00:00:00",
                   title="权益分派实施公告", columns=[dict(column_name="权益分派")])
    sector = _report(stockCode="", infoCode="AP202506021234567891", title="消费行业研究")
    _mock(monkeypatch,
          stock=[_report(), _report(), _report(infoCode="../../file"),
                 _report(infoCode="AP202505301234567890", publishDate="2025-05-31"),
                 _report(infoCode="AP202506081234567890", publishDate="2025-06-08"),
                 _report(infoCode="AP202506021234567892", stockCode="000001")],
          sectors=[sector], notices=[company],
          news=[_news(), _news(showTime="2025-06-07T16:00:00Z", code="202506081234567821"),
                _news(code="202506071234567811", title="创业板指数调整", stockList=[]),
                _news(code="202506071234567812", title="ETF 调仓公告", stockList=["0.159915"])])
    result = sources.collect_sources(UNIVERSE, "2025-06-07")
    assert not result["errors"]
    assert result["coverage"]["begin"] == "2025-06-01" and len(result["items"]) == 6
    reports = [r for r in result["items"] if r["kind"] == "report"]
    assert {r["code"] for r in reports} == {"", "600519"}
    report = next(r for r in reports if r["code"])
    assert report["rating"] == "增持" and report["title"] == "贵州茅台 年度点评"
    assert report["url"] == "https://pdf.dfcfw.com/pdf/H3_AP202506011234567890_1.pdf"
    assert "未读取正文" in report["summary"]
    assert next(r for r in result["items"] if r["kind"] == "filing")["url"].endswith(
        "/600519/AN202506041234567891.html")
    assert {r["title"]: r["code"] for r in result["items"] if r["kind"] == "news"} == {
        "年度股东大会": "600519", "创业板指数调整": "", "ETF 调仓公告": "159915"}
    assert result["items"][0]["published"] == "2025-06-07T23:59:59+08:00"
    json.dumps(result, allow_nan=False)


def test_partial_failure_keeps_first_page_and_other_source(monkeypatch):
    def fetch(url, **params):
        if url == sources._REPORTS and params["qType"] == 0:
            if params["pageNo"] == 1:
                return dict(data=[_report()], TotalPage=2, pageNo=1)
            raise sources.requests.Timeout("sensitive")
        if url == sources._NEWS:
            return {"data": {"fastNewsList": [_news()]}}
        return {"data": None}
    monkeypatch.setattr(sources, "_get", fetch)
    r = sources.collect_sources(UNIVERSE, "2025-06-07")
    assert set(r["errors"]) == {"stock_reports", "sector_reports", "notices"}
    assert "sensitive" not in str(r["errors"])
    assert [i["kind"] for i in r["items"]] == ["news", "report"]


def test_current_day_cutoff_at_midnight(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2025, 6, 8, 0, 0, 4, tzinfo=tz)
    monkeypatch.setattr(sources, "datetime", Clock)
    _mock(monkeypatch, news=[_news(showTime="2025-06-07T16:00:05Z"),
                             _news(showTime="2025-06-07T16:00:03Z", code="202506081234567881"),
                             _news()])
    result = sources.collect_sources(UNIVERSE, "2025-06-08", 1)
    assert [r["published"] for r in result["items"]] == ["2025-06-08T00:00:03+08:00"]
    with pytest.raises(ValueError):
        sources.collect_sources(UNIVERSE, "2025-06-09")


def test_generic_reports_capped_and_truncation_is_exposed(monkeypatch):
    rows = [_report(stockCode="", title="能源行业", infoCode=f"AP2025060612345678{i:02d}") for i in range(35)]
    _mock(monkeypatch, sectors=rows)
    result = sources.collect_sources(UNIVERSE, "2025-06-07")
    assert len(result["items"]) == 24
    assert result["coverage"]["sources"]["sector_reports"]["truncated"]


def test_get_uses_timeout_and_no_cookie(monkeypatch):
    mock = Mock()
    mock.return_value.json.return_value = {}
    monkeypatch.setattr(sources.requests, "get", mock)
    assert sources._get(sources._NEWS) == {}
    assert max(mock.call_args.kwargs["timeout"]) <= 10
    assert "cookies" not in mock.call_args.kwargs
    mock.return_value.raise_for_status.assert_called_once()
