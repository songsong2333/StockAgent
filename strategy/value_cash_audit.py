"""现金转化率对照。按同一批可见的年报比较，不用更早年份补齐缺失的总额。"""
from __future__ import annotations

import math

import pandas as pd

from backtest.portfolio import performance, simulate
from strategy.long_value import allocate_value, qualify


def _visible_totals(totals, day):
    seen = totals.loc[(totals.published < day) & (totals.period < totals.published)]
    key = ["code", "period", "published"]
    seen = seen.drop_duplicates(key + ["operating_cash", "net_profit", "parent_profit"])
    if seen.duplicated(key).any():
        raise ValueError("同日合并年报金额冲突")
    # 最后一个可见版本为准，不回填下一次更正。
    return {(r.code, r.period.year): r for r in seen.sort_values("published").itertuples()}


def compare_scores(scores, totals, params):
    """返回相同数据覆盖下的每股法、合并总额法和逐公司证据。"""
    matched, aggregate, checks = {}, {}, []
    for day, (funds, rows) in scores.items():
        available = _visible_totals(totals, day)
        old, new = [], []
        for row in rows:
            if "cash_ratio" not in row:
                continue
            code = row["code"]
            end = pd.Timestamp(row["period"]).year
            years = range(end - params["report_years"] + 1, end + 1)
            records = [available.get((code, y)) for y in years]
            check = dict(date=str(day.date()), code=code, name=row["name"], period=row["period"],
                         published=row["published"], per_share=row["cash_ratio"], covered=False,
                         original_eligible="score" in row, aggregate_eligible=False)
            checks.append(check)
            if any(r is None or not (math.isfinite(r.operating_cash) and math.isfinite(r.net_profit))
                   for r in records):
                check["reason"] = "同一报告期的合并总额不全或尚未可用"
                continue
            # 两套回填数据可能只有一方已更正。日期不一致时不能认定它们属于同一版本。
            if [str(r.published.date()) for r in records] != row["window_publications"]:
                check["reason"] = "每股数据与合并报表的版本日期不一致"
                continue
            old.append(row)
            cash = math.fsum(r.operating_cash for r in records)
            profit = math.fsum(r.net_profit for r in records)
            parent = [r.parent_profit for r in records]
            check.update(covered=True, total_published=str(max(r.published for r in records).date()),
                         operating_cash=cash, net_profit=profit)
            if all(pd.notna(v) and math.isfinite(v) for v in parent):
                check["parent_profit"] = math.fsum(parent)
            if any(r.net_profit <= 0 for r in records):
                check["reason"] = "合并净利润未连续为正"
                continue
            candidate = dict(row, cash_ratio=cash / profit)
            qualify(candidate, params, records[-1].operating_cash)
            new.append(candidate)
            check.update(consolidated=candidate["cash_ratio"], aggregate_eligible="score" in candidate,
                         reason="通过" if "score" in candidate else candidate["reason"])
        matched[day] = funds, old
        aggregate[day] = funds, new
    return matched, aggregate, checks


def audit_cash(cfg, bars, stocks, dates, tactical, start, scores, selections, totals, fixed):
    if totals is None or totals.empty:
        return {"warning": "未载入合并报表总额，无法检验股本变化对现金流筛选的影响。", "rows": []}
    value, it = cfg["value"], cfg["iteration"]
    profile = it["profiles"][it["baseline"]]
    first_signal = dates[dates.get_loc(start) - 1]
    matched, aggregate, checks = compare_scores(scores, totals, value)
    rows = []
    picked = {"original": {r["date"]: set(r["stocks"]) for r in selections}}
    for key, label, panel in [("original", "原股票池每股法", None), ("matched", "同覆盖每股法", matched),
                              ("aggregate", "同覆盖合并总额法", aggregate)]:
        if panel is None:
            weights = fixed
        else:
            core, _, history = allocate_value(dates, panel, stocks, value)
            picked[key] = {r["date"]: set(r["stocks"]) for r in history}
            weights = pd.concat([core * profile["value"], tactical * profile["swing"]], axis=1)
        ledger, fills = simulate(bars, weights, stocks, cfg["capital"], cfg["costs"],
                                 etf_limits=cfg["etf_open_limits"])
        result = performance(ledger, start)
        # 训练期的不同持仓会改变期初净值及整手数量。相同本金从现金重启以隔离该影响。
        restarted, _ = simulate(bars, weights.loc[first_signal:], stocks, cfg["capital"], cfg["costs"],
                                etf_limits=cfg["etf_open_limits"])
        fresh = performance(restarted, start)
        outside = fills.loc[fills.date >= start, "code"]
        count = int(outside.isin(stocks).sum())
        enough = (count and outside.isin(value["dividend"]).any() and outside.isin(tactical.columns).any()
                  and result["years"] >= it["min_oos_years"])
        passed = (result["cagr"] >= cfg["target_cagr"] and -result["max_dd"] <= cfg["max_drawdown"])
        rows.append(dict(scenario=label, stock_trades=count, passed=passed if enough else None,
                         fresh_cagr=fresh["cagr"], fresh_max_dd=fresh["max_dd"], **result))

    for check in checks:
        check["oos"] = str(first_signal.date()) <= check["date"] < str(dates[-1].date())
        for key, by_day in picked.items():
            check[key + "_selected"] = check["code"] in by_day[check["date"]]
    outside = [r for r in checks if r["oos"]]
    # 末日收盘形成的目标尚未成交，不将它算入已验证的持有区间。
    dates_out = sorted(d for d in picked["original"] if str(first_signal.date()) <= d < str(dates[-1].date()))
    changes = []
    for day in dates_out:
        before, same, after = (picked[k][day] for k in ("original", "matched", "aggregate"))
        if not before == same == after:
            changes.append(dict(date=day, coverage_out=sorted(before-same), coverage_in=sorted(same-before),
                                method_out=sorted(same-after), method_in=sorted(after-same)))
    return {
        "warning": "同覆盖比较只使用当时可见且与原筛选相同的连续年度。经营现金流和净利润均用合并总额，"
                   "净利润须逐年为正。历史版本可能不完整，实验不改主方案。",
        "rows": rows, "tested": len(outside), "covered": sum(r["covered"] for r in outside),
        "quarters": len(dates_out), "changes": changes, "checks": checks,
        "method_changes": sum(bool(r["method_out"] or r["method_in"]) for r in changes),
        "coverage_changes": sum(bool(r["coverage_out"] or r["coverage_in"]) for r in changes),
    }
