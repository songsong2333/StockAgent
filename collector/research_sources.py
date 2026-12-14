"""东方财富公开目录、公司公告与财经快讯。只返回可追溯的元数据，不消费外部指令。

检索窗口按北京时间计，包含 as_of 本日。目录只有日期时不捏造发布时间。
研报与快讯在本地筛选，公告按证券代码分批查询。单个来源出错不影响其他来源。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from html import unescape
import re
import time

import requests

_TZ = timezone(timedelta(hours=8))
_REPORTS = "https://reportapi.eastmoney.com/report/list"
_NEWS = "https://np-weblist.eastmoney.com/comm/web/getFastNewsList"
_NOTICES = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_THEMES = re.compile("A股|上证|深证|沪深|创业板|科创板|红利|股息|ETF|黄金|纳斯达克|纳指|"
                     "央行|美联储|利率|货币政策|社融|通胀|人民币|国债|CPI|PMI|GDP|"
                     "消费|白酒|食品|家电|能源|煤炭|石油|电力|通信|运营商|算力|光模块|芯片|半导体", re.I)
_MARKET_LIMIT = 24


def _get(url, **params):
    response = requests.get(url, params=params, timeout=(4, 8))
    response.raise_for_status()
    return response.json()


def _text(value, size=180):
    if not isinstance(value, str):
        return ""
    plain = re.sub(r"<[^>]*>", "", unescape(value))
    return " ".join(plain.split())[:size]


def _time(value):
    try:
        when = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        return when.astimezone(_TZ) if when.tzinfo else when.replace(tzinfo=_TZ)
    except (TypeError, ValueError):
        return None


def _reports(begin, end, sector, stats):
    # 与 AkShare stock_research_report_em 同源，按窗口而非逐只查询全部历史。
    params = dict(industryCode="*", industry="*", rating="*", ratingChange="*",
                  qType=int(sector), code="", pageSize=100, beginTime=begin, endTime=end)
    last_page = 2 if sector else 10
    for page in range(1, last_page + 1):
        payload = _get(_REPORTS, **params, pageNo=page, p=page, pageNum=page, pageNumber=page)
        rows = payload["data"]
        if not isinstance(rows, list) or int(payload["pageNo"]) != page:
            raise ValueError("研报分页响应异常")
        stats["pages"] += 1
        stats["scanned"] += len(rows)
        for row in rows:
            if not isinstance(row, dict):
                continue
            info = _text(row.get("infoCode"))
            if not re.fullmatch(r"AP[0-9]{10,24}", info):
                continue
            code = _text(row.get("stockCode"))
            title = _text(row.get("title"))
            issuer = _text(row.get("orgSName") or row.get("orgName"))
            if not issuer or not title or (not sector and not re.fullmatch("[0-9]{6}", code)):
                continue
            industry = _text(row.get("industryName") or row.get("indvInduName"), 35)
            if sector and not _THEMES.search(industry + title):
                continue
            item = dict(kind="report", code="" if sector else code, title=title, publisher=issuer,
                        published=row.get("publishDate"), url=f"https://pdf.dfcfw.com/pdf/H3_{info}_1.pdf",
                        summary=("行业研报目录" if sector else "个股研报目录") +
                                (f" · {industry}" if industry else "") + "，未读取正文")
            rating = _text(row.get("sRatingName"), 24)
            if not sector and rating not in ("", "-", "--", "无评级"):
                item["rating"] = rating
            yield item
        if page >= int(payload["TotalPage"]):
            return
    stats["truncated"] = True


def _notices(begin, end, codes, stats):
    # 公告不作研报或投资评级处理。仅查询所需的公开证券代码。
    for i in range(0, len(codes), 20):
        batch = codes[i:i+20]
        for page in range(1, 4):
            data = _get(_NOTICES, sr=-1, page_size=100, page_index=page, ann_type="A",
                        client_source="web", f_node=0, s_node=0, stock_list=",".join(batch),
                        begin_time=begin, end_time=end)["data"]
            rows = data["list"]
            if not isinstance(rows, list):
                raise ValueError("公告响应异常")
            stats["pages"] += 1
            stats["scanned"] += len(rows)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                info = _text(row.get("art_code"))
                if not re.fullmatch(r"AN[0-9]{10,24}", info):
                    continue
                for obj in row.get("codes") or []:
                    if not isinstance(obj, dict) or obj.get("stock_code") not in batch:
                        continue
                    code = obj["stock_code"]
                    types = [_text(c.get("column_name"), 32) for c in row.get("columns") or []
                             if isinstance(c, dict)]
                    yield dict(kind="filing", code=code, title=_text(row.get("title")),
                               publisher=_text(obj.get("short_name")) or "东方财富公告中心",
                               published=row.get("notice_date"),
                               url=f"https://data.eastmoney.com/notices/detail/{code}/{info}.html",
                               summary="公司公告目录" + (" · " + "、".join(types[:3]) if types else ""))
                    break
            if page * 100 >= int(data["total_hits"]):
                break
        else:
            stats["truncated"] = True


def _news(begin, universe, stats):
    # 快讯只回溯最近若干页；覆盖不足在结果中明示。链接不采用上游可任意指定的 URL。
    cursor = ""
    for _ in range(8):
        data = _get(_NEWS, client="web", biz="web_724", fastColumn=102, sortEnd=cursor,
                    pageSize=200, req_trace=int(time.time() * 1000))["data"]
        rows = data["fastNewsList"]
        if not isinstance(rows, list):
            raise ValueError("快讯响应异常")
        stats["pages"] += 1
        stats["scanned"] += len(rows)
        for row in rows:
            if not isinstance(row, dict):
                continue
            when = _time(row.get("showTime"))
            if when and when.date() < begin:
                return
            info, title = _text(row.get("code")), _text(row.get("title"))
            if not when or not title or not re.fullmatch("[0-9]{10,24}", info):
                continue
            tags = {v for v in row.get("stockList") or [] if isinstance(v, str)}
            # ETF 配置名称常为“新能源”“创业板”等宽泛主题，仅用交易所代码匹配。
            code = next((c for c, name in universe.items() if c.startswith(("0", "3", "6"))
                         and name and len(name) >= 3 and name in title), "")
            if not code:
                code = next((c for c in universe if ("1." if c[0] in "56" else "0.") + c in tags), "")
            if not code and not _THEMES.search(title):
                continue
            yield dict(kind="news", code=code, title=title, publisher="东方财富财经快讯",
                       published=when.isoformat(timespec="seconds"),
                       url=f"https://finance.eastmoney.com/a/{info}.html",
                       summary="财经快讯目录" + (" · 关联证券" if code else " · 市场与行业"))
        next_cursor = data.get("sortEnd")
        if not rows or not next_cursor:
            return
        if cursor == next_cursor:
            raise ValueError("快讯分页未推进")
        cursor = next_cursor
    stats["truncated"] = True


def collect_sources(universe: dict[str, str], as_of: str, lookback: int = 7) -> dict:
    """收集截至指定日的研报和新闻，返回 items、errors 和各来源的检索范围 coverage。"""
    now = datetime.now(_TZ)
    end = date.fromisoformat(as_of)
    if type(lookback) is not int or lookback < 1 or end > now.date():
        raise ValueError("日期不能在未来，lookback 必须为正整数")
    if not universe or any(not re.fullmatch(r"[0-9]{6}", c) for c in universe):
        raise ValueError("请提供六位股票或 ETF 代码及名称")
    begin = end - timedelta(days=lookback - 1)
    codes = sorted(c for c in universe if c.startswith(("0", "3", "6")))
    stats, errors, items = {}, {}, {}
    sources = {
        "stock_reports": lambda s: _reports(begin, end, False, s),
        "sector_reports": lambda s: _reports(begin, end, True, s),
        "notices": lambda s: _notices(begin, end, codes, s),
        "news": lambda s: _news(begin, universe, s),
    }
    for name, fetch in sources.items():
        state = stats[name] = dict(pages=0, scanned=0, kept=0, truncated=False)
        market = 0
        try:
            for item in fetch(state):
                when = _time(item["published"])
                if not when or not begin <= when.date() <= end or when > now or not item["title"]:
                    continue
                if (item["code"] and item["code"] not in universe) or item["url"] in items:
                    continue
                if not item["code"]:
                    if market >= _MARKET_LIMIT:
                        state["truncated"] = True
                        if name == "sector_reports":
                            break
                        continue
                    market += 1
                # 研报、公告目录只有名义发布日期。保留日级精度，不能当作零点已知。
                if name != "news":
                    item["published"] = when.date().isoformat()
                items[item["url"]] = item
                state["kept"] += 1
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
            errors[name] = f"{type(exc).__name__}，数据源查询不完整"
    ordered = sorted(items.values(), key=lambda r: r["published"], reverse=True)
    return {"items": ordered, "errors": errors,
            "coverage": dict(begin=str(begin), end=str(end), sources=stats, universe_size=len(universe))}
