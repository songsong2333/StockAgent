"""年度滚动复盘与模拟配置切换。研究结果单独存档，不写系统配置和实际持仓。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from agent.portfolio_tracking import observe, tracking_version
from agent.portfolio_ledger import export_ledger
from backtest.portfolio import performance, simulate, trade_calendar
from collector.portfolio_prices import load_prices, refresh_prices
from collector.value_fundamentals import WARNING, load_reports, refresh_reports
from common import load_config, resolve_data_path
from live.portfolio_brief import brief
from strategy.long_value import allocate_value, quarterly_scores, value_weights
from strategy.right_side import explain_swing, swing_weights


def settings(path=None):
    cfg = load_config(path or resolve_data_path("config/portfolio.yaml"))
    value, it = cfg["value"], cfg["iteration"]
    if not (0 < cfg["max_drawdown"] < 1 and cfg["target_cagr"] > 0
            and 0 < value["stock_fraction"] < 1 and value["slots"] >= 1
            and value["report_years"] >= 2 and it["train_years"] >= 1
            and it["min_oos_years"] >= 1 and it["min_improvement"] >= 0
            and it["baseline"] in it["profiles"]):
        raise ValueError("组合目标、选股条件或迭代参数无效")
    for p in it["profiles"].values():
        if not (p["value"] > 0 and p["swing"] > 0 and p["value"] + p["swing"] <= 1):
            raise ValueError("配置必须同时保留价值仓和波段仓，且不得加杠杆")
    if set(it["profiles"]) & {"benchmark", "baseline", "value", "swing"}:
        raise ValueError("方案名与内置对照组重名")
    if not all(0 < x < 1 for x in cfg["etf_open_limits"].values()):
        raise ValueError("ETF 开盘跳空阈值无效")
    return cfg


def universe(cfg):
    value = cfg["value"]
    leaders = load_config(resolve_data_path(value["leaders"]))["leaders"]
    sectors = {str(item["code"]).zfill(6): item["sector"] for item in leaders}
    items = load_config(resolve_data_path(value["watchlist"]))["stocks"]
    items = items + [item for item in leaders if item["sector"] in value["sectors"]]
    stocks = {}
    for item in items:
        code = str(item["code"]).zfill(6)
        stocks[code] = {"name": item["name"], "sector": sectors.get(code, "未分类")}
    etfs = [cfg["benchmark"], *value["dividend"], *cfg["swing"]["etfs"]]
    if (not stocks or not value["dividend"] or not cfg["swing"]["etfs"]
            or len(set(etfs)) != len(etfs) or set(stocks) & set(etfs)):
        raise ValueError("请检查成分是否为空或跨仓位重复")
    return stocks, etfs


def refresh(cfg, today, *, audit=False):
    root = resolve_data_path(cfg["directory"])
    stocks, etfs = universe(cfg)
    prices = refresh_prices(root / "prices", etfs, list(stocks), cfg["data_start"], str(today.date()))
    first = pd.Timestamp(cfg["start"]).year - cfg["value"]["report_years"] - 2
    # 新年初上一财年尚未集中披露，避免将空结果当作数据源故障。
    until = today.year if today.month >= 3 else today.year - 1
    years = list(range(first, until))
    status = {"prices": prices, "reports": refresh_reports(root / "reports", years, list(stocks))}
    if audit:
        from collector.value_totals import refresh_totals
        status["totals"] = refresh_totals(root / "totals", years, list(stocks))
    return status


def choose(scores, current, max_dd, min_improvement):
    """优先剔除超过回撤门槛的候选。通过者按净年化比较，改善过小时维持原方案。"""
    eligible = [name for name, m in scores.items() if -m["max_dd"] <= max_dd]
    if not eligible:
        return min(scores, key=lambda n: -scores[n]["max_dd"]), "全部超过回撤门槛，选择历史回撤最小的方案"
    best = max(eligible, key=lambda n: scores[n]["cagr"])
    if current not in eligible:
        return best, "原方案回撤超限，改用通过门槛的方案"
    if best == current or scores[best]["cagr"] - scores[current]["cagr"] < min_improvement:
        return current, "其他合格方案未达到最低年化改善幅度"
    return best, "通过回撤检查且净年化改善达到门槛"


def walk_forward(paths, cfg):
    """仅比较决策日以前年份的历史模拟结果。策略在信号形成后的下一交易日才可变化。"""
    it = cfg["iteration"]
    current = it["baseline"]
    dates = paths[current].index
    active = pd.Series(current, index=dates)
    decisions = []
    for day in dates[~dates.year.duplicated()]:
        first = pd.Timestamp(day.year - it["train_years"], 1, 1)
        if dates[0] > first + pd.Timedelta(days=7):
            continue
        train = dates[(dates >= first) & (dates < day)]
        if len(train) < 210 * it["train_years"]:
            continue
        scores = {name: performance(frame.loc[frame.index < day], first) for name, frame in paths.items()}
        previous = current
        current, reason = choose(scores, previous, cfg["max_drawdown"], it["min_improvement"])
        active.loc[day:] = current
        decisions.append({"date": str(day.date()), "train_start": str(train[0].date()),
                          "train_end": str(train[-1].date()), "previous": previous, "profile": current,
                          "reason": reason, "scores": scores})
    return active, decisions


def _quality(cfg, bars, reports, stocks, dates, requested):
    last = dates[-1]
    problems = []
    missing_once, missing_confirmed = set(), set()
    ahead = []
    # 仅凭其他标的实际出现的交易记录核对日历，不推测假期、上市前或停牌期间的交易日。
    first = max(pd.Timestamp(cfg["start"]), bars[cfg["benchmark"]].date.min())
    if (requested - last).days > 4:
        problems.append("基准行情距指定日超过 4 天")
    for code, df in bars.items():
        if not df.date.eq(last).any():
            problems.append(f"{code} 行情未更新到基准末日")
        if code != cfg["benchmark"]:
            extra = df.date.between(first, requested) & ~df.date.isin(dates)
            if "volume" in df:
                extra &= df.volume.isna() | (df.volume > 0)
            days = df.date[extra]
            if (days > last).any():
                ahead.append(code)
            # 单个数据源多出一天可能是错行，两个不同标的互证时才判定基准漏日。
            gaps = set(days[days < last])
            missing_confirmed.update(missing_once & gaps)
            missing_once.update(gaps)
        if code not in stocks and not df.empty:
            missing = dates[(dates >= df.date.min()) & ~dates.isin(df.date)]
            if len(missing) > 5:
                problems.append(f"{code} 上市后缺少 {len(missing)} 个交易日")
            if "volume" in df:
                suspect = df.volume.eq(0) & df.high.gt(df.low) & df.date.isin(dates)
                if suspect.any():
                    problems.append(f"{code} 有 {suspect.sum()} 天成交量为零且存在价格波动，需联网刷新核验")
    if ahead:
        problems.append(f"{len(ahead)} 只标的行情晚于基准末日 {last.date()}，请核对基准行情")
    if missing_confirmed:
        examples = "、".join(str(d.date()) for d in sorted(missing_confirmed)[:3])
        problems.append(f"基准日历缺少多只标的共同交易日 {len(missing_confirmed)} 天（{examples}）")
    no_reports = sorted(set(stocks) - set(reports.code))
    if no_reports:
        problems.append("缺少年报的股票 " + "、".join(no_reports))
    if reports.empty or (last - reports.published.max()).days > cfg["value"]["max_publication_days"]:
        problems.append("没有近期可用的年报版本")
    if (last - dates[0]).days < 365:
        problems.append("回测不足一年，年化仅是短期外推")
    return problems


def _passes(metric, cfg):
    return (metric["cagr"] >= cfg["target_cagr"]
            and -metric["max_dd"] <= cfg["max_drawdown"])


def _assess(metrics, problems, cfg):
    """双倍成本重放相同信号，不在压力测试或留出区间挑参数。"""
    def verdict(key):
        if problems or metrics[key] is None:
            return "证据不足，不能判定达标"
        if _passes(metrics[key], cfg):
            return "历史样本外达到研究门槛，仍需前瞻验证"
        return "历史样本外未同时达到收益和回撤门槛"

    baseline, trial = metrics["baseline"], metrics["oos"]
    issues = []
    if problems or not (trial and baseline):
        issues.append("样本或数据不足")
    else:
        if not _passes(trial, cfg):
            issues.append("收益或回撤不合格")
        if not _passes(metrics["stress_oos"], cfg):
            issues.append("双倍成本下未通过")
        if not _passes(metrics["open_oos"], cfg):
            issues.append("假设 ETF 开盘可成交时未通过")
        if trial["cagr"] < baseline["cagr"] + cfg["iteration"]["min_improvement"]:
            issues.append("相对固定配置改善不足")
        if trial["max_dd"] < baseline["max_dd"]:
            issues.append("回撤高于固定配置")
    decision = "保留为实验候选，" + "、".join(issues) if issues else "可提请复核，未经前瞻确认不自动替换"
    main = verdict("baseline")
    if not problems and baseline and _passes(baseline, cfg):
        if not all(_passes(metrics[k], cfg) for k in ("open_baseline", "stress_baseline", "recent_baseline")):
            main = "主情景历史达标，但未通过全部敏感性检验"
    return main, {"verdict": verdict("oos"), "decision": decision, "eligible": not issues}


def _annual(paths, start):
    if start is None:
        return []
    dates = paths["baseline"].index
    rows = []
    for year in dates[dates >= start].year.unique():
        idx = dates[(dates >= start) & (dates.year == year)]
        prior = dates[dates.get_loc(idx[0]) - 1]
        changes = {key: float(p.equity.loc[idx[-1]] / p.equity.loc[prior] - 1) for key, p in paths.items()}
        rows.append({"year": int(year), "start": str(idx[0].date()), "end": str(idx[-1].date()), **changes})
    return rows


def _audit(cfg, bars, reports, stocks, fixed, adaptive, tactical, start, reference,
           scores, selections, totals):
    """仅做对照复算。检验结果不参与挑选配置，也不覆盖样本外主指标。"""
    from backtest.portfolio_delay import audit_delay
    from backtest.portfolio_windows import audit_windows, window_summary
    from strategy.portfolio_universe_audit import audit_universe
    from strategy.value_cash_audit import audit_cash

    pools = audit_universe(cfg, bars, reports, stocks, fixed.index, tactical, start, scores=scores)
    full = pools["rows"][0]
    for field in ("cagr", "max_dd", "trades", "fees"):
        if not np.isclose(full[field], reference[field], atol=1e-9, rtol=1e-10):
            raise ValueError(f"股票池审计未复现主方案 {field}")
    windows = {}
    for name, targets in [("baseline", fixed), ("adaptive", adaptive)]:
        rows = audit_windows(cfg, bars, stocks, targets, start)
        windows[name] = {"rows": rows, "summary": window_summary(rows)}
    delay = audit_delay(cfg, bars, stocks, fixed, adaptive, start)
    cash = audit_cash(cfg, bars, stocks, fixed.index, tactical, start, scores, selections, totals, fixed)
    return {"pools": pools, "windows": windows, "delay": delay, "cash": cash,
            "warning": "每月首个信号日起从现金跟随当时目标，次日开盘建仓，统计满期窗口。区间高度重叠，通过比例不代表未来成功概率。"}


def research(cfg, bars, reports, stocks, requested, *, audit=False, totals=None):
    """完整复算，显式截断所有输入，返回报告、净值明细、成交记录和每日目标。"""
    requested = pd.Timestamp(requested).normalize()
    benchmark = cfg["benchmark"]
    value, swing, it = cfg["value"], cfg["swing"], cfg["iteration"]
    required = [benchmark, *value["dividend"], *swing["etfs"], *stocks]
    missing = set(required) - set(bars)
    if missing:
        raise ValueError("行情文件不全，请执行 --refresh，缺少 " + "、".join(sorted(missing)))
    bars = {c: bars[c].loc[bars[c].date <= requested].copy() for c in required}
    for code, df in bars.items():
        if (df.attrs.get("basis") not in {"hfq", "total_return", "qfq"}
                or df.attrs.get("is_proxy") or not {"raw_open", "raw_close"} <= set(df)):
            raise ValueError(f"{code} 需要来源明确的复权行情和原始开收盘价格")
    calendar = trade_calendar(bars, benchmark, requested)
    dates = calendar[calendar >= pd.Timestamp(cfg["start"])]
    if len(dates) < 2:
        raise ValueError("指定日期前的交易日不足")
    reports = reports.loc[(reports.published < dates[-1]) & reports.code.isin(stocks)]
    problems = _quality(cfg, bars, reports, stocks, dates, requested)
    scores = quarterly_scores(bars, dates, reports, stocks, value)
    core, details, selections = allocate_value(dates, scores, stocks, value)
    etfs = {c: bars[c] for c in swing["etfs"]}
    tactical = swing_weights(etfs, calendar, swing).loc[dates]

    def replay(weights, quarterly=True, *, costs=None, limits=True):
        return simulate(bars, weights, stocks, cfg["capital"], costs or cfg["costs"],
                        quarterly=quarterly, etf_limits=cfg["etf_open_limits"] if limits else None)

    targets, paths, fills = {}, {}, {}
    for name, p in it["profiles"].items():
        targets[name] = pd.concat([core * p["value"], tactical * p["swing"]], axis=1)
        paths[name], fills[name] = replay(targets[name])
    active, decisions = walk_forward(paths, cfg)
    used = targets[it["baseline"]].copy()
    for name in active.unique():
        mask = active == name
        used.loc[mask] = targets[name].loc[mask]
    portfolio, trial_trades = replay(used)
    base = it["baseline"]
    trades = fills[base]
    paths["benchmark"], _ = replay(pd.DataFrame({benchmark: 1.}, index=dates), quarterly=False)
    paths["baseline"] = paths[it["baseline"]]
    paths["value"], _ = replay(core)
    paths["swing"], _ = replay(tactical)
    first = dates.searchsorted(pd.Timestamp(decisions[0]["date"]), side="right") if decisions else len(dates)
    start = dates[first] if first < len(dates) else None
    metrics = {"full": performance(paths[base]), "adaptive_full": performance(portfolio)}
    for key, path in [("oos", portfolio), *[(k, paths[k]) for k in ("benchmark", "baseline", "value", "swing")]]:
        metrics[key] = performance(path, start) if start is not None else None
    doubled = {key: (amount if key == "lot" else 2 * amount) for key, amount in cfg["costs"].items()}
    for key, weights in [("baseline", targets[base]), ("oos", used)]:
        stressed, _ = replay(weights, costs=doubled)
        immediate, _ = replay(weights, limits=False)
        metrics["stress_" + key] = performance(stressed, start) if start is not None else None
        metrics["open_" + key] = performance(immediate, start) if start is not None else None
    # 用更短的年报时效上限重复检验主方案，不把试验结果反馈到选股规则。
    recent_core, _, recent_log = value_weights(bars, dates, reports, stocks,
                                               {**value, "max_period_days": min(730, value["max_period_days"])})
    main = it["profiles"][base]
    fresh, _ = replay(pd.concat([recent_core * main["value"], tactical * main["swing"]], axis=1))
    metrics["recent_baseline"] = performance(fresh, start) if start is not None else None
    oos = metrics["oos"]
    if not oos or oos["years"] < it["min_oos_years"]:
        problems.append("样本外区间不足规定年限")
    if oos:
        executed = trades.loc[trades.date >= start, "code"]
        for label, pool in [("个股", stocks), ("红利 ETF", value["dividend"]), ("波段", swing["etfs"])]:
            if not executed.isin(pool).any():
                problems.append(f"样本外没有{label}成交")
    verdict, experiment = _assess(metrics, problems, cfg)
    annual = _annual({"baseline": paths[base], "adaptive": portfolio, "benchmark": paths["benchmark"]}, start)

    names = {**value["dividend"], **swing["etfs"], **{c: s["name"] for c, s in stocks.items()}}
    allocation = [{"code": c, "name": names[c], "weight": float(w),
                   "sleeve": "波段" if c in etfs else "价值"} for c, w in targets[base].iloc[-1].items() if w > 0]
    allocation.append({"code": "CASH", "name": "现金", "weight": max(0., 1 - float(targets[base].iloc[-1].sum())),
                       "sleeve": "现金"})
    curve = pd.DataFrame({"portfolio": portfolio.equity, "benchmark": paths["benchmark"].equity,
                          "baseline": paths["baseline"].equity}) / cfg["capital"]
    curve["date"] = dates.strftime("%Y-%m-%d")
    warnings = problems + [WARNING, "使用当前股票池回放历史，存在选样偏差。估值用未复权价与年报每股指标，未重建报告期后送转股本变化。",
                           "分红按复权口径再投资，未模拟到账延迟和零股限制。涨跌停与滑点为估算。模型目标不代表真实持仓。"]
    corrections = [
        dict(code=code, date=str(row.date.date()), sina_volume=0, tencent_lots=float(row.tencent_lots))
        for code, frame in bars.items() if "tencent_lots" in frame
        for row in frame.dropna(subset=["tencent_lots"]).itertuples()
    ]
    if corrections:
        warnings.append(f"{len(corrections)} 根 ETF 日线的新浪成交量为零但价格有波动，"
                        "经腾讯同日未复权开高低收一致且成交手数为正核验，按有成交处理。")
    if oos and _passes(oos, cfg) != _passes(metrics["open_oos"], cfg):
        warnings.append("实验候选是否达到门槛取决于极端跳空时的成交假设，结果不稳健。")
    if start is not None:
        ages = [(pd.Timestamp(row["date"]) - pd.Timestamp(period)).days
                for row in selections if pd.Timestamp(row["date"]) >= dates[first - 1]
                for period in row["periods"].values()]
        if ages:
            recent_n = sum(len(row["stocks"]) for row in recent_log if pd.Timestamp(row["date"]) >= dates[first - 1])
            warnings.append(f"样本外 {len(ages)} 个季度选股席位中，有 {sum(x > 730 for x in ages)} 个"
                            f"使用了报告期末距决策日超过 730 天的年报。时效限制为 730 天后共有 {recent_n} 个席位。")
    report = {
        "as_of": str(dates[-1].date()), "requested_as_of": str(requested.date()),
        "target_cagr": cfg["target_cagr"], "max_drawdown": cfg["max_drawdown"],
        "metrics": metrics, "decisions": decisions, "profile": active.iloc[-1],
        "experiment": experiment, "annual": annual, "main_profile": base,
        "allocations": [] if problems else allocation, "warnings": warnings, "problems": problems, "verdict": verdict,
        "value_date": selections[-1]["date"], "value": details, "selections": selections,
        "swing": [dict(row, name=names[row["code"]]) for row in explain_swing(etfs, calendar, swing)],
        "curve": curve.to_dict("records"), "config": cfg, "reports": len(reports), "corrections": corrections,
        "sources": {c: {**df.attrs, "rows": len(df), "end": str(df.date.max().date()) if len(df) else None}
                    for c, df in bars.items()},
    }
    if audit and not problems:
        report["audit"] = _audit(cfg, bars, reports, stocks, targets[base], used, tactical, start,
                                 metrics["baseline"], scores, selections, totals)
    daily = paths[base].assign(adaptive_equity=portfolio.equity, benchmark_equity=paths["benchmark"].equity)
    return report, daily, trades, targets[base], trial_trades, used


def latest_report(path=None):
    cfg = settings(path)
    file = resolve_data_path(cfg["directory"]) / "latest.json"
    if not file.exists():
        return None
    report = json.loads(file.read_text(encoding="utf-8"))
    forward = report.get("forward", {})
    if forward.get("version") != tracking_version(cfg, universe(cfg)[0]):
        message = "配置或股票池已变更，仅保留原版历史指标。请重新运行组合研究。"
        report["problems"].append(message)
        report["warnings"].append(message)
        report.update(allocations=[], swing=[], value=[], verdict="旧版历史回测，不能判定当前方案达标")
    return report


def save_run(root, result, *, publish):
    report, daily, trades, targets, trial_trades, trial_targets = result
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True)
    run_id = hashlib.sha256(payload.encode()).hexdigest()[:12]
    out = root / "runs" / f"{report['as_of']}-{run_id}"
    out.mkdir(exist_ok=True, parents=True)
    if not (out / "report.json").exists():
        export_ledger(root, out, report.get("forward"))
        daily.to_csv(out / "daily.csv", index_label="date")
        trades.to_csv(out / "trades.csv", index=False)
        targets.to_csv(out / "targets.csv", index_label="date")
        trial_trades.to_csv(out / "adaptive_trades.csv", index=False)
        trial_targets.to_csv(out / "adaptive_targets.csv", index_label="date")
        if report.get("audit"):
            audit = report["audit"]
            pd.DataFrame(audit["pools"]["rows"]).to_csv(out / "pools.csv", index=False)
            pd.DataFrame(audit["delay"]).to_csv(out / "delay.csv", index=False)
            if audit["cash"].get("checks"):
                pd.DataFrame(audit["cash"]["checks"]).to_csv(out / "cash_checks.csv", index=False)
            windows = [dict(strategy=key, **row) for key, group in audit["windows"].items()
                       for row in group["rows"]]
            pd.DataFrame(windows).to_csv(out / "windows.csv", index=False)
        (out / "report.md").write_text(brief(report), encoding="utf-8")
        (out / "report.json").write_text(payload, encoding="utf-8")
    if publish:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(root / "latest.json")
    return out


def run(cfg, as_of=None, *, update=False, save=True, require_today=False, audit=False):
    now = pd.Timestamp.now(tz="Asia/Shanghai")
    today = now.tz_localize(None).normalize()
    day = pd.Timestamp(as_of).normalize() if as_of is not None else today
    if pd.isna(day) or day > today:
        raise ValueError("复盘日期无效或晚于今天")
    if update and (as_of is not None or not save):
        raise ValueError("--refresh 会更新缓存，请与历史回放或 --no-save 分开使用")
    # 盘中供应商可能已写入尚未收盘的日线。
    if day == today and now.hour < 16:
        day -= pd.Timedelta(days=1)
    root = resolve_data_path(cfg["directory"])
    stocks, etfs = universe(cfg)
    if update:
        status = refresh(cfg, day, audit=audit)
        failures = {k: s["failed"] for k, s in status.items() if s["failed"]}
        if failures:
            raise ValueError(f"部分数据更新失败，未发布报告，详见 {failures}")
    bars = load_prices(root / "prices", [*etfs, *stocks])
    reports = load_reports(root / "reports")
    totals = None
    if audit:
        from collector.value_totals import load_totals
        totals = load_totals(root / "totals")
    result = research(cfg, bars, reports, stocks, day, audit=audit, totals=totals)
    if require_today and result[0]["as_of"] != str(today.date()):
        raise ValueError("今日基准收盘数据尚不可用，不发布旧信号")
    if save and as_of is None:
        report = result[0]
        forward = observe(root, cfg, bars, stocks, result, now)
        report["forward"] = forward
        if forward["revisions"]:
            report["warnings"].append(f"检测到 {len(forward['revisions'])} 个已结算日的行情输入变化，保留原模拟账。")
        if forward["pending_reason"]:
            report["allocations"] = []
            report["warnings"].append(forward["pending_reason"])
        if forward["conflict"]:
            report["allocations"] = []
            report["warnings"].append("同一行情日重算目标有差异，前瞻记录保留首次结果，暂停展示重算权重。")
    out = save_run(root, result, publish=as_of is None) if save else None
    return result[0], out
