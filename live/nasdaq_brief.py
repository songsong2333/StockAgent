"""纳指日评。保留操作依据、数据时点和风险提示，输出可直接使用的本地文本。"""
from __future__ import annotations

from typing import List, Optional


def _pct(v, digits=1) -> str:
    try:
        return f"{float(v):+.{digits}%}"
    except Exception:
        return "n/a"


def _num(v, digits=3) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return "n/a"


def _action_icon(action: str) -> str:
    return {"进场": "🟢", "持有": "🔵", "减仓": "🟠", "观望": "⚪",
            "空仓等待": "⚪", "无数据": "⚫"}.get(action, "⚪")


# ------------------------------------------------------------------ 分块
def sec_header(res: dict) -> str:
    snap = res.get("snapshot") or {}
    score = snap.get("score")
    score_dca = snap.get("score_dca")
    gate = (res.get("selection") or {}).get("gate") or {}
    lvl = "偏多" if (score or 0) > 0.2 else "偏空" if (score or 0) < -0.2 else "中性"
    lines = [
        f"**美股数据截至**: {(res.get('selection') or {}).get('asof') or snap.get('asof') or 'n/a'}",
        f"**因子方向分**: {score} ({lvl})　**定投分**: {score_dca}",
    ]
    if gate.get("level"):
        lines.append(f"**全池溢价水位**: {gate.get('level')}　{gate.get('note', '')}")
    return "\n".join(lines)


def sec_dca(res: dict) -> str:
    d = res.get("dca") or {}
    if not d.get("enabled"):
        return "**策略① 每日定投**\n⏸ 已关闭: " + str(d.get("reason", ""))
    L = ["**策略① 每日定投**"]
    if d.get("paused"):
        L.append("⏸ **今日暂停定投**")
        L.append(f"原因: {d.get('reason', '')}")
        L.append(f"（参考: 若无溢价约束, 今日应投 ¥{d.get('daily_amount_base', 0):.0f} "
                 f"× 倍率 {d.get('mult_base', 0):.2f}）")
        return "\n".join(L)
    from live.nasdaq_intraday_brief import buy_amount_lines
    head = next((o for o in (res.get("buys") or {}).get("orders", []) if o.get("base_shares", 0)), None)
    if head:
        L.extend(buy_amount_lines(head))
    else:
        L.append(f"总预算参考 ¥{d.get('total_amount', 0):.2f}（尚无股数执行计划；含底仓与加仓预算）")
    selected = next(iter((d.get("per_etf") or {}).values()), {})
    L.append(f"  日基础预算 ¥{d.get('daily_amount_base', 0):.2f} × 当日倍率 {selected.get('mult', 0):.3f}"
             "（倍率预算参考；实际执行金额以分档股数为准）")
    if d.get("oversold_depth"):
        L.append(f"  当前相对近一年高点回撤 {_pct(d.get('oversold_depth'))} → 超跌加码 "
                 f"×{d.get('oversold_boost', 1):.2f}")
    return "\n".join(L)


def sec_trend(res: dict) -> str:
    ts = res.get("trend") or []
    if not ts:
        return "**策略② 趋势交易 · 候选池观察**\n无可用标的(数据未采集?)"
    L = ["**策略② 趋势交易 · 候选池观察**（候选池 ≤3 只）"]
    L.append("　口径: 括号里第一个是**策略趋势状态**(在场/空仓), 第二个是**影子策略动作**；"
             "这是候选池观察，不代表你的实际持仓操作；持仓建议见「你的持仓 · 波段卖出」。")
    for t in ts:
        if t.get("action") == "无数据":
            L.append(f"· `{t.get('code')}` 无数据: {t.get('reason', '')}")
            continue
        icon = _action_icon(t.get("action", ""))
        L.append(f"{icon} `{t.get('code')}` **{t.get('name', '')}** → **{t.get('action')}**")
        row = [f"   收盘 {_num(t.get('close'))} / MA {_num(t.get('ma'))}"]
        if t.get("trail_stop"):
            row.append(f"移动止损 {_num(t.get('trail_stop'))}")
        L.append("　".join(row))
        prem = t.get("premium")
        if prem is not None:
            L.append(f"   溢价 {_pct(prem)}")
        if not t.get("holding"):
            L.append("   策略趋势状态: 空仓")
        if t.get("blockers"):
            for b in t["blockers"]:
                L.append(f"   ⚠️ {b}")
    return "\n".join(L)


def sec_premium(res: dict) -> str:
    """全池溢价表 —— 这是简报里最该被认真看的一块。"""
    pm = sorted([x for x in (res.get("premium_table") or []) if x.get("premium") is not None],
                key=lambda x: x["premium"])
    sel = res.get("selection") or {}
    picks = {p["code"] for p in (sel.get("picks") or [])}
    buyable = {p["code"] for p in (sel.get("buyable") or [])}
    if not pm:
        return "**全池溢价**\n无溢价数据(需先跑采集)"
    L = ["**全池溢价水位**（低→高；👇 = 入选跟踪）"]
    for x in pm:
        mark = "👇" if x["code"] in picks else "　"
        tag = ""
        if x["code"] in buyable:
            tag = " ✅底仓可买"
            if x["code"] not in {p["code"] for p in sel.get("add_buyable", [])}:
                tag += "；加仓已闸门"
        elif x.get("blocked"):
            tag = " ⛔绝对熔断排除"
        else:
            tag = " 暂不可买（数据或账户约束）"
        stale = x.get("nav_stale_days")
        stale_note = f" (净值已旧 {stale} 天)" if isinstance(stale, (int, float)) and stale >= 3 else ""
        # 决策口径是 z(相对近 60 日自身常态的 σ 倍数), 不是全历史分位。
        # 全历史分位把"溢价几乎不存在"的 2014-2023 当分母, 会让当前 regime 的常态
        # 恒久显示成"99 分位 ⚠️ 历史极值" —— 那个告警以前天天在响, 反而没人看了。
        z = x.get("premium_z")
        anchor = x.get("premium_anchor")
        pc = x.get("premium_pct")
        if z is not None and anchor is not None:
            pct_note = (f"　近{x.get('premium_regime_n')}日 z={z:+.2f}σ"
                        f"（常态 {anchor:.1%}）")
        elif isinstance(pc, (int, float)):
            pct_note = f"　全历史分位 {pc:.0%}"
        else:
            pct_note = ""
        L.append(f"{mark} `{x['code']}` {x.get('name', '')}　{_pct(x.get('premium'))}"
                 f"{tag}{pct_note}{stale_note}")
    if any(x.get("premium_anchor") is not None for x in pm):
        L.append("　（z = 当前溢价相对【近 60 日自身常态】的标准差倍数, 择时/闸门看 z，选标的先看绝对溢价；"
                 "全历史分位仅供参考, 2014-2023 溢价中位仅 0.4%, 会把现常态显示成 99 分位）")
    rej = sel.get("rejected") or []
    if rej:
        L.append(f"　未进入展示池（仅影响展示；买入资格由全池约束决定）: "
                 f"{', '.join(r.get('code', '') for r in rej)}")
    adv = (sel.get("gate") or {}).get("advice")
    if adv:
        L.append(f"　→ {adv}")
    return "\n".join(L)


def sec_factors(res: dict) -> str:
    snap = res.get("snapshot") or {}
    fs = snap.get("factors") or {}
    if not fs:
        return ""
    w = snap.get("weights") or {}
    L = ["**因子明细**（方向分 ∈[-1,1]，正=看多）"]
    for name, x in sorted(fs.items(), key=lambda kv: -abs(kv[1].get("score") or 0)):
        ww = w.get(name, 0)
        if ww == 0:
            continue                      # 权重 0 的因子不值得占播报版面
        raw = x.get("raw") or {}
        raw_s = "  ".join(f"{k}={v}" for k, v in list(raw.items())[:3])
        L.append(f"· **{x.get('label', name)}** {x.get('score')}　(w={ww})")
        if raw_s:
            L.append(f"   {raw_s}")
    zeros = [n for n, v in w.items() if v == 0]
    if zeros:
        L.append(f"　(权重为 0、暂不参与方向判断: {', '.join(zeros)})")
    return "\n".join(L)


def sec_risk(res: dict) -> str:
    sel = res.get("selection") or {}
    gate = sel.get("gate") or {}
    L = ["**⚠️ 风险提示**"]
    used = []
    if gate.get("blocked") or gate.get("level") in ("高", "极高"):
        z_lo = gate.get("premium_z_min")
        used.append(
            f"**全池溢价高于自身近期常态**（最低 {(gate.get('premium_min') or 0):.1%}、"
            f"最高 {(gate.get('premium_max') or 0):.1%}"
            + (f"，z {z_lo:+.2f}σ" if z_lo is not None else "") + "）。"
            "口径提醒: 持续高溢价是【regime, 不是入场时的一次性损失】—— 它只在"
            "「买入溢价 − 卖出溢价」的差价里体现。需防范【溢价收缩风险】"
            "(例如 QDII 额度放开、溢价回到 1~2%)。")
    L.append("· 溢价 = 场内价 ÷ 估算净值 − 1；估算净值 = 最新披露净值 × "
             "(1 + 纳指自净值日起涨幅), 净值披露滞后越久越不可信。")
    L.append("· 定价口径: 锚 = 该 ETF 近 60 日溢价的【中位数】(regime 事实水平), "
             "目标 = 锚 − 0.5σ 且距现价不超过 1.5pp; z ≥ 2.5σ 时熔断。"
             "这基于一个【假设】——高溢价是当前常态。若你认为它只是尖峰, "
             "把 nasdaq.intraday.target_q 调到 −1.5σ 以内, 并接受更低的成交率。")
    L.append("· 趋势策略回测口径: 纳斯达克综合指数 2004-2026(22年, 含三次熊市), "
             "年化 10.7% / 最大回撤 -30.1% / 22年仅 8 笔交易；买入持有同期 12.2% / -55.6%。")
    L.append("· 因子在日/周级别实测预测力很弱(全样本 |Rank-IC| 多在 0.01~0.08), "
             "不要把方向分当成择时信号。")
    L.append("· 本播报是规则化输出, 非投资建议。")
    return "\n".join([L[0]] + used + L[1:])


# ------------------------------------------------------------------ 组装
def build_sections(res: dict, brief_mode="advice") -> List[str]:
    """按简版或完整版组装段落。"""
    from live.nasdaq_intraday_brief import candidate_section, sell_sections, fill_command, account_section
    if brief_mode == "advice":
        from live.nasdaq_intraday_brief import build_sections as action_sections
        secs = action_sections(res, brief_mode="advice")
        secs.append("规则化输出，非投资建议")
        return secs
    dca = res.get("dca") or {}
    buys = res.get("buys") or {}
    secs = [account_section(res), sec_header(res), candidate_section((buys or dca).get("picks") or [], (buys or dca).get("chosen"), buys or dca), sec_dca(res)]
    secs.append("**你的持仓 · 波段卖出**")
    secs.extend(sell_sections(res.get("sells") or {}))
    secs.extend([sec_trend(res), sec_premium(res)])
    streak = int(buys.get("paused_streak_days", 0))
    if streak >= int(buys.get("pause_alert_days", 5)):
        secs.insert(0, f"⚠️ 已连续 {streak} 个交易日未买入（熔断原因: {buys.get('paused_reason')}）")
    f = sec_factors(res)
    if f:
        secs.append(f)
    secs.append(sec_risk(res))
    command = fill_command(buys)
    if command and not dca.get("paused"):
        secs.append(command)
    return secs


def build_brief(cfg: dict, res: Optional[dict] = None, brief_mode=None) -> dict:
    """返回纯文本、原始段落和对应的策略结果。"""
    if res is None:
        from strategy.nasdaq_strategy import run
        res = run(cfg)
    from live.nasdaq_intraday_brief import configured_brief_mode
    title = (cfg.get("nasdaq") or {}).get("brief_title", "📈 纳指定投 + 趋势 每日策略")
    asof = res.get("asof") or ""
    secs = build_sections(res, brief_mode or configured_brief_mode(cfg))
    text = "\n".join([f"{title} | {asof}", "━" * 20]
                     + [s.replace("**", "").replace("`", "") for s in secs])
    return {"title": f"{title} | {asof}", "sections": secs, "text": text, "asof": asof, "res": res}


def save_brief(cfg: dict, brief: dict) -> str:
    """将每日简报保存到本地。"""
    from common import ensure_dir, resolve_data_path
    base = resolve_data_path(cfg.get("paths", {}).get("nasdaq_dir", "data/nasdaq"))
    path = ensure_dir(base / "briefs") / f"{brief.get('asof') or 'latest'}.md"
    path.write_text(brief["text"] + "\n", encoding="utf-8")
    return str(path)
