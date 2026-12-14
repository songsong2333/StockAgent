"""证券研究的采集和复核入口。行情、新闻及研报独立处理，保留每次运行的覆盖情况。"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from agent import portfolio
from agent.research_memory import add_source, connect, research_root, review, statistics
from collector.portfolio_prices import load_prices, refresh_prices
from collector.research_sources import collect_sources
from common import resolve_data_path
from strategy.research_rsi import price_snapshot


def universe(cfg):
    stocks, _ = portfolio.universe(cfg)
    names = {code: item["name"] for code, item in stocks.items()}
    names.update(cfg["value"]["dividend"])
    names.update(cfg["swing"]["etfs"])
    names.setdefault(cfg["benchmark"], cfg["benchmark"])
    return names


def shanghai_now():
    return pd.Timestamp.now(tz="Asia/Shanghai")


def cutoff(now):
    return str((now - pd.Timedelta(days=int(now.hour < 16))).date())


def _prices(cfg, names):
    folder = resolve_data_path(cfg["directory"]) / "prices"
    return load_prices(folder, list(names))


def prices(cfg, code="", period=14, as_of=None):
    """只读。历史查询截断收盘序列，不将刚抓到的研报回填到报告期。"""
    names = universe(cfg)
    day = cutoff(shanghai_now())
    if as_of:
        if pd.isna(pd.Timestamp(as_of)):
            raise ValueError("无效行情日期")
        day = min(day, str(pd.Timestamp(as_of).date()))
    if code and code not in names:
        raise ValueError("代码不在组合研究池")
    rows = price_snapshot(_prices(cfg, names), names, day, period)
    return {"cutoff": day, "period": period, "rows": [r for r in rows if not code or r["code"] == code],
            "warning": "原始收盘价供展示，日收益和 Wilder RSI 使用复权行情。以逐行日期为准，指标不直接触发交易。"}


def _refresh(cfg, now):
    """先核实基准末日。只在当日收盘日线已就绪时追加组合模拟账。"""
    day = cutoff(now)
    benchmark = cfg["benchmark"]
    folder = resolve_data_path(cfg["directory"]) / "prices"
    result = refresh_prices(folder, [benchmark], [], cfg["data_start"], day)
    if result["failed"]:
        raise ValueError("基准 ETF 行情更新失败")
    last = result["updated"][benchmark]["end"]
    if last == str(now.date()):
        report, path = portfolio.run(cfg, update=True, require_today=True)
        if report["problems"]:
            raise ValueError("；".join(report["problems"]))
        return {"market_date": last, "portfolio": "已完成收盘复盘", "archive": str(path)}
    # 休市日或盘前只补缺口，不为同一行情日重复生成组合指令。
    stocks, etfs = portfolio.universe(cfg)
    cached = _prices(cfg, universe(cfg))
    stale = {c for c in [*etfs, *stocks]
             if c not in cached or str(cached[c].date.max().date()) < last}
    if stale:
        result = refresh_prices(folder, sorted(stale.intersection(etfs)), sorted(stale.intersection(stocks)),
                                cfg["data_start"], day)
        if result["failed"]:
            raise ValueError("部分行情无法补齐 " + "、".join(result["failed"]))
    if now.hour >= 16 and now.weekday() < 5:
        from scripts.run_portfolio import after_close
        if after_close(now):
            raise ValueError("今日收盘行情尚未就绪，组合账本未推进")
    return {"market_date": last, "portfolio": "盘前或休市，沿用已有组合结果"}


def _store_report(root, data):
    out = root / "daily" / data["date"]
    out.mkdir(exist_ok=True, parents=True)
    path = out / (pd.Timestamp(data["created"]).strftime("%H%M%S%f") + ".json")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, allow_nan=False, indent=2)
    Path(tmp.name).replace(path)
    return str(path)


def daily(agent_cfg, cfg, lookback=14):
    """联网运行一轮；脚本做检索和实证复核，阅读原文后的观点由 Skill 以 learn 追加。"""
    now = shanghai_now()
    root = research_root(agent_cfg)
    names = universe(cfg)
    errors = {}
    try:
        quotes = _refresh(cfg, now)
    except Exception as exc:
        errors["market"] = f"{type(exc).__name__}，{str(exc)[:200]}"
        quotes = {"portfolio": "更新异常，检查组合报告日期"}
    try:
        bars = _prices(cfg, names)
        prices_today = price_snapshot(bars, names, cutoff(now))
        invalid = [r["code"] for r in prices_today if r["rsi"] is None]
        if invalid:
            errors["rsi"] = "无有效 RSI 的标的 " + "、".join(invalid)
    except Exception as exc:
        errors["prices"] = f"{type(exc).__name__}，{str(exc)[:150]}"
        bars, prices_today = {}, []
    try:
        feed = collect_sources(names, str(now.date()), lookback=lookback)
    except Exception as exc:
        feed = {"items": [], "coverage": {}, "errors": {"sources": type(exc).__name__}}
    errors.update(feed["errors"])
    created = shanghai_now().isoformat()
    added, fresh, samples = Counter(), [], {}
    with connect(root, write=True) as db:
        for item in feed["items"]:
            try:
                sid, new = add_source(db, item, created)
            except (TypeError, KeyError, ValueError) as exc:
                errors["invalid_source"] = str(exc)[:120]
                continue
            kind = item["kind"]
            if new:
                fresh.append(sid)
                added[kind] += 1
            label = "stock_reports" if kind == "report" and item["code"] else kind
            if len(samples.setdefault(label, [])) < 3:
                samples[label].append({"id": sid, **item})
        for row in prices_today:
            if row["date"] and row["rsi"] is not None:
                db.execute("INSERT OR IGNORE INTO quotes VALUES(?,?,?,?)",
                           (row["code"], row["date"], created, json.dumps(row, ensure_ascii=False, allow_nan=False)))
        checked = review(db, bars, cutoff(now), created) if bars and not errors.get("market") else None
        if not feed["items"]:
            errors.setdefault("sources", "未检索到可用材料，不能据此推断没有新闻或研报")
        summary = {"date": str(now.date()), "created": created, "added": dict(added), "errors": errors,
                   "market": quotes, "coverage": feed["coverage"], "prices": len(prices_today),
                   "price_dates": dict(Counter(str(p["date"]) for p in prices_today)),
                   "rsi_states": dict(Counter(p["state"] for p in prices_today)),
                   "resolved": len(checked["resolved"]) if checked else None,
                   "waiting": len(checked["waiting"]) if checked else None}
        db.execute("INSERT INTO runs VALUES (?,?)", (created, json.dumps(summary, ensure_ascii=False)))
        stats = statistics(db)
    details = {**summary, "new_ids": fresh, "prices_detail": prices_today, "review": checked,
               "samples": samples, **stats}
    path = _store_report(root, details)
    return {**summary, "samples": samples, "archive": path, **stats,
            "warning": "来源只包含可核对的目录信息。需阅读原文后再记结论，未到期的假设不计入命中。"}
