"""命令行和存档共用的简报。"""
from __future__ import annotations


def forward_summary(forward):
    """页面和简报仅使用同一结算截止日的账户与收益，旧报告不推断结算情况。"""
    end = forward.get("locked_through")
    n = forward.get("locked_sessions") or 0
    caption = f"目标留档 {forward.get('observations', 0)} 次"
    if end:
        period = f"{forward['start']} 至 {end}" if forward.get("start") else f"截至 {end}"
        caption += f"，{period} 已结算 {n} 个后续交易日"
    notices = []
    if "locked_through" not in forward:
        notices.append("旧版报告缺少前瞻结算记录，请重新运行组合研究。")
    if forward.get("pending_reason"):
        notices.append(f"结算暂停。{forward['pending_reason']}")
    if forward.get("revisions"):
        days = "、".join(forward["revisions"])
        notices.append(f"{days} 的行情发生修订，已锁定的成交与估值保持原记录。")

    rows = []
    for key, label in (("baseline", "固定配置"), ("adaptive", "滚动调权")):
        account = (forward.get("accounts") or {}).get(key)
        if not end or not account:
            continue
        row = dict(label=label, equity=account["equity"], cash=account["cash"],
                   positions=account.get("positions") or [], pending=account.get("pending") or [],
                   last_fills=account.get("last_fills") or [])
        metrics = forward.get(key) or {}
        if n > 0 and metrics.get("end") == end and metrics.get("total_return") is not None:
            row.update(total_return=metrics["total_return"], max_dd=metrics["max_dd"],
                       drawdown=account["drawdown"])
            if metrics.get("full_year", (metrics.get("years") or 0) >= 1) and metrics.get("cagr") is not None:
                row["cagr"] = metrics["cagr"]
        rows.append(row)
    if not any("total_return" in r for r in rows):
        caption += "，暂无前瞻收益"
    if forward.get("status") and "locked_through" in forward:
        caption += "。" + forward["status"].rstrip("。")
    if forward.get("carried_sessions"):
        caption += f"。其中 {forward['carried_sessions']} 个交易日沿用旧目标"
    if forward.get("review"):
        review = forward["review"]
        if review["baseline"] == review["adaptive"]:
            caption += "。两个账户均为「" + review["baseline"] + "」"
        else:
            caption += f"。固定配置为「{review['baseline']}」，调权实验为「{review['adaptive']}」"
    return caption + "。", notices, rows


def _forward_lines(forward):
    caption, notices, rows = forward_summary(forward)
    lines = ["", "## 前瞻模拟", "", caption, *notices]
    for row in rows:
        lines.extend(["", f"### {row['label']}模拟账户", "",
                      f"净资产 {row['equity']:,.2f} 元，现金 {row['cash']:,.2f} 元。"])
        if "total_return" in row:
            stats = (f"累计收益 {row['total_return']:.2%}，最大回撤 {row['max_dd']:.2%}，"
                     f"当前回撤 {row['drawdown']:.2%}")
            if "cagr" in row:
                stats += f"，年化 {row['cagr']:.2%}"
            lines.append(stats + "。")
        holdings = [f"{p['code']}（{p['weight']:.2%}）" for p in row.get("positions", [])]
        lines.append("已结算模拟持仓为" + "、".join(holdings) + "。" if holdings else "当前模拟账户空仓。")
        if row.get("pending"):
            lines.append("待处理的模拟调仓涉及 " + "、".join(row["pending"]) + "。")
    return lines


def brief(report):
    metrics = report["metrics"]
    baseline = metrics["baseline"]
    lines = ["# 组合研究 · " + report["as_of"], "",
             f"研究目标为净年化 ≥ {report['target_cagr']:.1%}，最大回撤幅度 ≤ {report['max_drawdown']:.1%}。",
             f"主方案采用{report['main_profile']}。{report['verdict']}。",
             f"滚动调权实验{report['experiment']['verdict']}。{report['experiment']['decision']}。", ""]
    if baseline:
        lines.extend([f"## 样本外检验 · {baseline['start']} 至 {baseline['end']}", "",
                      "| 组合 | 净年化 | 最大回撤 | 累计收益 | 交易次数 | 费用和滑点（元） |",
                      "|---|---:|---:|---:|---:|---:|"])
        for k, label in [("baseline", "固定配置"), ("stress_baseline", "固定配置双倍成本"),
                         ("oos", "滚动调权"), ("stress_oos", "滚动调权双倍成本"),
                         ("open_baseline", "固定配置 ETF 开盘可成交"), ("open_oos", "滚动调权 ETF 开盘可成交"),
                         ("recent_baseline", "固定配置年报不超过 730 天"),
                         ("value", "单独价值仓"), ("swing", "单独波段仓"), ("benchmark", "基准 ETF")]:
            m = metrics[k]
            lines.append(f"| {label} | {m['cagr']:.2%} | {m['max_dd']:.2%} | {m['total_return']:.2%} "
                         f"| {m['trades']} | {m['fees']:,.0f} |")
        lines.extend(["", "## 分年净收益", "", "| 区间 | 固定配置 | 滚动调权 | 基准 ETF |", "|---|---:|---:|---:|"])
        for y in report["annual"]:
            lines.append(f"| {y['start']} 至 {y['end']} | {y['baseline']:.2%} | "
                         f"{y['adaptive']:.2%} | {y['benchmark']:.2%} |")
    if report.get("audit"):
        audit = report["audit"]
        lines.extend(["", "## 不同起投时间", "", audit["warning"], "",
                      "| 方案 | 期限 | 同时达标 | 年化中位数 | 最低年化 | 最低年化对应区间 | 最深回撤 |",
                      "|---|---:|---:|---:|---:|---|---:|"])
        for key, label in (("baseline", "固定配置"), ("adaptive", "调权实验")):
            for w in audit["windows"][key]["summary"]:
                lines.append(f"| {label} | {w['months']} 个月 | {w['passed']}/{w['n']} | {w['median']:.2%} | "
                             f"{w['min_cagr']:.2%} | {w['worst_start']} 至 {w['worst_end']} | {w['max_dd']:.2%} |")
        lines.extend(["", "## 更换股票池", "", audit["pools"]["warning"], "",
                      "| 固定配置 | 股票数 | 个股成交 | 净年化 | 最大回撤 | 检验 |",
                      "|---|---:|---:|---:|---:|---|"])
        for row in audit["pools"]["rows"]:
            conclusion = row["note"] or ("通过" if row["passed"] else "未通过")
            lines.append(f"| {row['scenario']} | {row['pool_size']} | {row['stock_trades']} | "
                         f"{row['cagr']:.2%} | {row['max_dd']:.2%} | {conclusion} |")
        if audit.get("delay"):
            lines.extend(["", "## 延迟响应", "", "将收盘信号和调仓日一同顺延，按延后时点重新计算份额。",
                          "", "| 方案 | 额外延迟 | 净年化 | 最大回撤 |", "|---|---:|---:|---:|"])
            for row in audit["delay"]:
                strategy = "固定配置" if row["strategy"] == "baseline" else "调权实验"
                lines.append(f"| {strategy} | {row['delay']} 个交易日 | {row['cagr']:.2%} | {row['max_dd']:.2%} |")
        cash = audit.get("cash")
        if cash:
            lines.extend(["", "## 现金转化率口径", "", cash["warning"]])
        if cash and cash["rows"]:
            lines.extend(["", f"样本外可核对 {cash['covered']}/{cash['tested']} 个公司季度。"
                          f"共 {cash['quarters']} 个选股季度，覆盖差异改变其中 {cash['coverage_changes']} 个季度的入选名单，"
                          f"计算方法改变 {cash['method_changes']} 个季度的名单。",
                          "", "| 口径 | 延续原账户年化 | 最大回撤 | 同本金重新建仓年化 | 重启最大回撤 |",
                          "|---|---:|---:|---:|---:|"])
            for row in cash["rows"]:
                label = row["scenario"] + ("（证据不足）" if row["passed"] is None else "")
                lines.append(f"| {label} | {row['cagr']:.3%} | {row['max_dd']:.3%} | "
                             f"{row['fresh_cagr']:.3%} | {row['fresh_max_dd']:.3%} |")
    lines.extend(["", "## 滚动调权记录", ""])
    for d in report["decisions"]:
        lines.append(f"- {d['date']} 依据 {d['train_start']} 至 {d['train_end']} 的数据选择"
                     f"「{d['profile']}」。{d['reason']}。")
    if not report["decisions"]:
        lines.append("尚未完成训练期。")
    if report.get("forward"):
        lines.extend(_forward_lines(report["forward"]))
    if report["allocations"]:
        lines.extend(["", "## 主方案模型权重", "", f"最近一次价值筛选日为 {report['value_date']}。", ""])
        for a in report["allocations"]:
            lines.append(f"- {a['name']}（{a['code']}） {a['weight']:.1%}")
        lines.extend(["", "## 波段观察", ""])
        for row in report["swing"]:
            lines.append(f"- {row['name']}（{row['code']}） {row['reason']}")
    lines.extend(["", "## 证据范围", ""] + ["- " + item for item in report["warnings"]])
    if report.get("corrections"):
        lines.extend(["", "## 成交量交叉核验", "", "| ETF | 日期 | 新浪原始份数 | 腾讯成交手数 |",
                      "|---|---|---:|---:|"])
        for row in report["corrections"]:
            lines.append(f"| {row['code']} | {row['date']} | {row['sina_volume']} | {row['tencent_lots']:,.0f} |")
    return "\n".join(lines) + "\n"
