"""按季选股。只使用决策日前已可见的年报版本和当日未复权收盘价。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def screen(reports, prices, stocks, as_of, params, held=()):
    """连续盈利、现金流、ROE 与估值四道筛选，行业分散，同分优先原持仓。"""
    return _select(_score(reports, prices, stocks, as_of, params), params, held)


def _score(reports, prices, stocks, as_of, params):
    """单家公司只依赖本身的财报和价格，审计不同股票池时可共用分数。"""
    day = pd.Timestamp(as_of).normalize()
    visible = reports.loc[(reports.published < day) & (reports.period < reports.published)]
    visible = visible.drop_duplicates(["code", "period", "published", "eps", "bps", "roe", "ocfps"])
    if visible.duplicated(["code", "period", "published"]).any():
        raise ValueError("同日披露的年报数值冲突")
    visible = visible.sort_values(["period", "published"]).drop_duplicates(["code", "period"], keep="last")
    histories = {code: rows for code, rows in visible.groupby("code")}
    count = params["report_years"]
    results = []
    for code, item in stocks.items():
        row = dict(code=code, name=item["name"], sector=item["sector"], selected=False)
        results.append(row)
        history = histories.get(code)
        if history is None or len(history) < count:
            row["reason"] = "已公开年报不足"
            continue
        history = history.tail(count)
        last = history.iloc[-1]
        row.update(period=str(last.period.date()), published=str(last.published.date()), source=last.source)
        if not np.all(np.diff(history.period.dt.year) == 1):
            row["reason"] = "缺少连续年度报告"
            continue
        if ((day - last.period).days > params["max_period_days"] or
                (day - last.published).days > params["max_publication_days"]):
            row["reason"] = "报告已过期"
            continue
        px = prices.get(code, np.nan)
        if not np.isfinite(px) or px <= 0:
            row["reason"] = "缺少当日未复权价格"
            continue
        if not np.isfinite(history[["eps", "bps", "roe", "ocfps"]].to_numpy(float)).all():
            row["reason"] = "年报字段不完整"
            continue
        if history.eps.min() <= 0 or last.bps <= 0:
            row["reason"] = "盈利不连续或净资产非正"
            continue
        roe = float(history.roe.median())
        cash = float(history.ocfps.sum() / history.eps.sum())
        pe, pb = float(px / last.eps), float(px / last.bps)
        row.update(pe=pe, pb=pb, roe=roe, cash_ratio=cash, price=float(px),
                   window_publications=[str(d.date()) for d in history.published])
        qualify(row, params, last.ocfps)

    return results


def qualify(row, params, last_cash):
    """在相同的估值及质量约束下重新判定，避免替代现金流口径沿用旧分数。"""
    row.pop("score", None)
    issues = []
    if row["roe"] < params["min_roe"]:
        issues.append("ROE 偏低")
    if row["cash_ratio"] < params["min_cash_ratio"] or last_cash <= 0:
        issues.append("现金流不足")
    if row["pe"] > params["max_pe"] or row["pb"] > params["max_pb"]:
        issues.append("估值超限")
    if not issues:
        row["score"] = float(1 / row["pe"] + row["roe"])
    row["reason"] = "、".join(issues) if issues else "同业限额或排名靠后"


def _select(results, params, held):
    chosen, sectors = [], set()
    ranked = sorted((r for r in results if "score" in r),
                    key=lambda r: (-r["score"], r["code"] not in held, r["code"]))
    for row in ranked:
        if len(chosen) >= params["slots"]:
            break
        sector = row["sector"]
        if sector in sectors:
            continue
        sectors.add(sector)
        chosen.append(row["code"])
        row.update(selected=True, reason="通过盈利、现金流及估值筛选")
    return chosen, results


def quarterly_scores(bars, calendar, reports, stocks, params):
    """每季度首日收盘的可用红利 ETF 和个股评分，不涉及排序和席位分配。"""
    funds = list(params["dividend"])
    prices = pd.DataFrame(index=calendar)
    for code, df in bars.items():
        if "raw_close" not in df or (code not in stocks and code not in funds):
            continue
        df = df.set_index("date")
        valid = np.isfinite(df.raw_close) & (df.raw_close > 0)
        if "volume" in df:
            valid &= df.volume.isna() | (df.volume > 0)
        prices[code] = df.raw_close.where(valid)
    decisions = calendar[~calendar.to_period("Q").duplicated()]
    scores = {}
    for day in decisions:
        px = prices.loc[day]
        available = [code for code in funds if px.get(code, 0) > 0]
        scores[day] = available, _score(reports, px, stocks, day, params)
    return scores


def allocate_value(calendar, scores, stocks, params):
    """对指定股票池逐季独立排名，保留本情景的前季持仓作为同分时的依据。"""
    weights = pd.DataFrame(0., index=pd.DatetimeIndex(scores), columns=[*params["dividend"], *stocks])
    history, chosen, details = [], [], []
    slot = params["stock_fraction"] / params["slots"]
    for day, (available, rows) in scores.items():
        candidates = [row.copy() for row in rows if row["code"] in stocks]
        chosen, details = _select(candidates, params, chosen)
        weights.loc[day, chosen] = slot
        if available:
            weights.loc[day, available] = (1 - slot * len(chosen)) / len(available)
        periods = {r["code"]: r["period"] for r in details if r["selected"]}
        history.append({"date": str(day.date()), "stocks": chosen, "funds": available, "periods": periods})
    return weights.reindex(calendar, method="ffill"), details, history


def value_weights(bars, calendar, reports, stocks, params):
    """季度首个交易日收盘更新目标，空缺股票份额并入可用红利 ETF。"""
    scores = quarterly_scores(bars, calendar, reports, stocks, params)
    return allocate_value(calendar, scores, stocks, params)
