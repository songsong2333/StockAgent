"""纳指盘中简报。标准输出供 Agent 消费，本地审计供收盘复核。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import List, Optional

import pandas as pd

from common import setup_logger

log = setup_logger("live.nasdaq_intraday_brief")


def _pct(v, digits=2) -> str:
    try:
        return f"{float(v):+.{digits}%}"
    except Exception:
        return "n/a"


def _money(v) -> str:
    try:
        return f"{float(v):,.0f}"
    except Exception:
        return "?"


# ------------------------------------------------------------------ 组装
def buy_amount_lines(head, brief_mode="full"):
    """最终底仓股数与金额可验算；独立展示加仓预算及启用状态。"""
    enabled = head.get("add_shares", 0) > 0
    return [f"💰 **底仓计划金额 ¥{head['base_amount']:.2f}**（总股数夹逼及额度约束后）",
            f"　{head['code']} {head.get('name', '')}　{head['price']:.4f} × {head['base_shares']:,} 股 ≈ ¥{head['base_amount']:.2f}",
            f"　加仓预算 ¥{head.get('add_budget_cny', head.get('add_amount', 0)):.2f}（本次{'已启用' if enabled else '未启用'}）；可执行金额 ¥{head.get('add_amount', 0):.2f}" +
            (f" = {head['add_shares']:,} 股 × {head['target_price']:.4f}（限价，两档择一）" if enabled else "（本次不挂加仓单）")]


def build_title(p: dict, brief_mode="full") -> str:
    ts = pd.Timestamp(p.get("asof") or datetime.now())
    if brief_mode == "advice":
        return f"📈 纳指建议 | {ts:%m-%d %H:%M}"
    return f"📈 纳指{'盘前情报' if p.get('mode') == 'premarket' else '盘中指令'} | {ts:%m-%d %H:%M}"


def build_sections(p: dict, brief_mode="advice") -> List[str]:
    """组装简报各段。"""
    advice = brief_mode == "advice"
    secs: List[str] = [account_section(p, brief_mode)]
    if p.get("mode") == "premarket":
        if advice:
            secs.append("**今日动作**　暂停：等待新鲜 ETF 报价，未产生 ETF 买卖建议")
            secs.extend(warning_sections(p))
            return secs
        intel = p.get("premarket") or {}
        lead = p.get("lead") or {}
        futures = intel.get("futures") or p.get("futures") or list((lead.get("by_sym") or {}).values())
        secs.append("**盘前情报**　等待新鲜 ETF 报价，不出 ETF 买卖建议")
        secs.append("**期指**\n" + "\n".join(
            f"　{r.get('sym', r.get('name'))} {r['price']:,.1f} ({_pct(r.get('pct'))})"
            for r in futures))
        secs.append(f"nq_lead（报价昨收口径）: {_pct(intel.get('nq_lead'))}；nq_lead_daily（日线口径）: {_pct(intel.get('nq_lead_daily'))}；仅展示与累积")
        secs.append("**参考溢价**\n" + intel.get("reference_note", "不据以决策") + "\n" +
                    "\n".join(f"　{r['code']} {_pct(r.get('premium'))}｜{r.get('quote_stale_reason', '')}"
                                for r in intel.get("reference_premiums", [])))
        if p.get("notes"):
            secs.append("**估值与数据提示**\n" + "\n".join(p["notes"]))
        return secs
    buys = p.get("buys") or {}
    orders = [o for o in (buys.get("orders") or []) if o.get("target_price")]
    head = orders[0] if orders else None

    # ---- 买入
    if head is None:
        note = (buys.get("note") or ((p.get("dca") or {}).get("reason") if advice else None) or (orders[0].get("reason") if orders else "无可用标的"))
        secs.append(f"**{'今日动作' if advice else '今日定投'}**　⛔ 暂停\n{note}")
    else:
        if "base_shares" in head:
            L = ["**今日动作　底仓（按市价）**" if advice else "**今日定投　底仓（按市价）**"] + buy_amount_lines(head, brief_mode) + [
                 "　✅ 市价成交，不等回落（执行建议，实际成交以交易记录为准）" if head['base_shares'] else f"　暂停：{head.get('reason')}",
                 "**加仓档（溢价低于常态时才挂）**"]
            if head['add_shares']:
                L.append(f"　目标价 {head['target_price']:.4f} × {head['add_shares']:,} 股 ≈ {_money(head['add_amount'])} 元　⏳ 等回落 {max(0, -head['gap_pct']):.2%}")
                L.append(f"　第二档(挂更低) {head['tier2_price']:.4f} × {head['tier2_shares']:,} 股；两档择一，共用加仓预算")
            else:
                z = head.get('premium_z')
                zs = f"z={z:+.2f}σ" if z is not None else "z 缺失"
                L.append(f"　（{zs} → 今日不挂加仓档：{head.get('paused_reason')}）")
            if not advice:
                L.append(f"　公平净值 {head['fair']:.4f}｜目标溢价 {head['target_premium']:+.2%}｜参考目标买入价 {head['target_price']:.4f}")
            if not advice:
                L.append(f"　账户硬额度 {buys.get('strategy_cap_cny') if buys.get('strategy_cap_cny') is not None else '未配置'} 元；策略市值 {buys.get('strategy_market_value_cny')} 元；未决买入占用 {_money(buys.get('submitted_pending_buy'))} 元")
            if not advice:
                L.append(f"　日预算 {_money(buys.get('budget_total'))} 元，已用 {_money(buys.get('spent_today'))} 元")
        else:
            # 兼容旧审计记录的渲染。
            L = [f"**今日定投**　{head['code']} {head.get('name', '')}",
                 f"　参考目标买入价 {head['target_price']} × {head.get('shares', 0)} 股",
                 f"　{head.get('reason', '')}"]
        secs.append("\n".join(L))
    secs.append(candidate_section(buys.get("picks") or [], buys.get("chosen"), buys, brief_mode))
    trend = buys.get('trend') or {}
    from strategy.nasdaq_trend_state import COMPONENTS
    score = float(trend.get('score', 0))
    parts = []
    for k in COMPONENTS:
        v = (trend.get('components') or {}).get(k)
        parts.append(k[2:] + (' n/a' if v is None else f' {v:+.2f}'))
    secs.append(f"**趋势态**　trend_score {score:+.2f}（{'上行' if score > 0 else '下行' if score < 0 else '中性'}）\n　" + ' | '.join(parts) if not advice else f"**趋势态**　trend_score {score:+.2f}（{'上行' if score > 0 else '下行' if score < 0 else '中性'}）")
    streak = int(buys.get('paused_streak_days', 0))
    if not advice:
        secs.append(f"暂停 streak　{streak} 个交易日")
    if streak >= int(buys.get('pause_alert_days', 5)):
        secs.insert(0, f"⚠️ 已连续 {streak} 个交易日未买入（熔断原因: {buys.get('paused_reason')}）—— 请确认 regime 是否已漂移")

    secs.extend(sell_sections(p.get("sells") or {}, brief_mode))

    # ---- 期指/情绪
    lead = p.get("lead") or {}
    by = lead.get("by_sym") or {}
    if by and not advice:
        parts = [f"{k} {by[k]['price']:,.1f}({_pct(by[k].get('pct'))})"
                 for k in ("NQ", "ES", "VX", "CL", "GC") if k in by]
        s = "**期指**　" + " | ".join(parts)
        if lead.get("nq_lead") is not None:
            s += (f"\n　nq_lead（报价昨收口径）{_pct(lead.get('nq_lead'))}；"
                  f"nq_lead_daily（日线口径）{_pct(lead.get('nq_lead_daily'))}；仅展示与累积")
        secs.append(s)

    # ---- 风险/降级
    lines = [f"· {r}" for r in (p.get("risks") or [])]
    lines += [f"· {n}" for n in (p.get("notes") or [])]
    if advice:
        secs.extend(warning_sections(p))
    elif lines:
        secs.append("**⚠️ 提示**\n" + "\n".join(lines[:4]))
    command = fill_command(buys)
    if command:
        secs.append(command)
    return secs


PREFERENCE_REASON_TEXT = {
    "": "无需改选(偏好标的即最低溢价)",
    "no_holding": "偏好标的(159941)已无持仓",
    "delta_ge_1pp": "偏好标的溢价高于最低者 ≥1pp",
    "not_buyable": "偏好标的不可买(数据/熔断/额度)",
    "strategy_cap_reached": "账户策略额度用尽",
    "strategy_market_value_unavailable": "持仓缺价，策略市值无法估值",
}


def candidate_section(picks: list, chosen: Optional[dict], context: Optional[dict] = None, brief_mode="full") -> str:
    lines = ['**候选池（今日只投最"合适"的 1 只）**']
    context = context or {}
    if brief_mode == "advice":
        pref = context.get("preference") or {}
        reason = pref.get("reason")
        selected = f"{chosen['code']} {chosen.get('name', '')}" if chosen else "无可买标的"
        if not chosen:
            why = PREFERENCE_REASON_TEXT.get(reason) or reason or context.get("note") or "数据有效性、绝对熔断或账户额度限制"
            return f"今日选中 {selected}；未选中原因 {why}"
        # 选中了也如实说明为什么没用偏好标的 —— 否则「no_holding」这种内部代码会一直挂在建议里。
        why = PREFERENCE_REASON_TEXT.get(reason, reason) if reason else "按绝对溢价取最低"
        return f"今日选中 {selected}；未用偏好标的：{why}"
    counts = context.get("counts") or {}
    if counts:
        lines.append(f"　池子大小 {counts.get('pool', 0)} / 数据有效数 {counts.get('valid', 0)} / 底仓可买数 {counts.get('base_buyable', counts.get('buyable', 0))} / 加仓可买数 {counts.get('add_buyable', 0)} / 展示数 {counts.get('display', len(picks))}")
    lines.append("　展示池受 max_select 限制；买入可选池按全池约束筛选；持仓管理池含全部真实持仓，退出不受展示上限影响。")
    lines.append('　z 闸门是“加仓”的闸门，不是“今天不买”的闸门。')
    pref = context.get("preference") or {}
    if pref.get("triggered"):
        lines.append(f"　159941 大流动性偏好：基准 {pref['baseline']['code']}，差 {pref['preference_delta'] * 100:.3f}pp，预计多付 {pref['expected_extra_amount']:.2f} 元（按日基础预算与剩余额度估计）；仅调整新增预算去向。")
    for p in picks:
        selected = chosen is not None and p["code"] == chosen["code"]
        z = p.get("premium_z")
        zs = f"z={z:+.2f}σ" if z is not None else "z=n/a"
        tag = " ← 选中（约束后最低溢价 / 159941 大流动性偏好）" if selected else ""
        if p.get("held"):
            tag += "　持仓"
        base_codes = {r['code'] for r in pref.get('buyable', [])}
        add_codes = {r['code'] for r in pref.get('add_buyable', [])}
        if p['code'] in base_codes and p['code'] not in add_codes:
            order = next((o for o in context.get('orders', []) if o['code'] == p['code']), {})
            tag += f"　加仓已闸门（{zs}）"
            if selected:
                n = order.get('base_shares', 0)
                if order:
                    tag += f"；底仓仍按市价买 {n} 股" if n > 0 else "；底仓受因子、预算或额度约束暂无数量"
                else:
                    tag += "；底仓资格保留，可执行股数见底仓指令"
        elif p.get("blocked"):
            tag += "　⛔绝对熔断排除"
        lines.append(f"　{'✅' if selected else '　'} {p['code']} {p.get('name', '')}　"
                     f"溢价 {_pct(p.get('premium'))}（{zs}）{tag}")
    if not chosen:
        lines.append("　今日未选中可买标的：数据有效性、绝对熔断或账户额度限制；原因 " + str(pref.get("reason") or "见闸门详情"))
    return "\n".join(lines)


def sell_sections(sells: dict, brief_mode="full") -> List[str]:
    """日频与盘中共用同一卖出展示口径。"""
    secs = []
    # ---- 卖出
    pos = sells.get("positions") or []
    if pos:
        for s in pos:
            L = [f"**波段卖出**　{s['code']} {s.get('name', '')}　持仓 {s['shares']:,} 股"
                 f"（均价 {s['avg_cost']:.4f}，"
                 + ("盈亏待行情核实" if s.get("reason") else "已回本" if s["pnl_pct"] is None else f"浮盈 {_pct(s['pnl_pct'])}") + "）"]
            if s.get("reason"):
                L.append("　" + s["reason"])
            if "sellable_shares" in s:
                L.append(f"　可卖数：{s['sellable_shares'] if s['sellable_shares'] is not None else '未知，数量待核实'}；未决卖单占用 {s.get('reserved_shares', 0)} 股")
            for t in s["tranches"]:
                hit = "【已达】" if t.get("hit") else f"距现价 {_pct(t['dist_pct'])}"
                mark = "　⚠" if t.get("protective") else "　"
                quantity = (f"触发时全部已确认可卖余仓（当前名义 {t['shares']:,} 股）"
                            if t.get("quantity_rule") == "all_confirmed_remaining"
                            else f"名义 **{t['shares']:,}** 股（按触发时余仓重算）")
                L.append(f"{mark}{t['kind']} **{t['target_price']}** 卖 {quantity}"
                         f"　{hit}")
            if s.get("execution_protocol"):
                L.append("　互斥退出组：" + s["execution_protocol"]["description"])
            # 只解释非显然的那几档, 避免消息变长
            prot = [t for t in s["tranches"] if t.get("protective")]
            if prot:
                L.append("　" + "；".join(f"{t['kind']}: {t['reason']}" for t in prot))
            secs.append("\n".join(L))
    else:
        ref = sells.get("reference")
        if ref and brief_mode != "advice":
            tg = " | ".join(f"{t['kind']} {t['price']}({_pct(t['dist_pct'])})"
                            for t in ref["targets"])
            secs.append(f"**波段卖出**　当前空仓, 无需卖出\n"
                        f"　若按目标价 {ref['assumed_entry']} 建仓({ref['code']}), "
                        f"参考止盈止损: {tg}")
        else:
            secs.append("**波段卖出**　当前空仓, 无需卖出")

    if brief_mode == "advice":
        secs = [s.replace("**波段卖出**", "**卖出建议**") for s in secs]
    if sells.get("notes"):
        secs.append("\n".join(sells["notes"]))
    return secs


def fill_command(buys: dict) -> str:
    head = next((o for o in buys.get("orders", []) if o.get("shares", 0) > 0), None)
    if head is None:
        return ""
    shares = head.get("base_shares") or head.get("add_shares") or head["shares"]
    price = head.get("price") if head.get("base_shares") else head.get("target_price")
    return f"📝 成交后回填：python scripts/nasdaq_pos.py buy {head['code']} {shares} {price:.4f}"


def build_footer(p: dict, brief_mode="full") -> str:
    ts = pd.Timestamp(p.get("asof") or datetime.now())
    if brief_mode == "advice":
        return "规则化输出，非投资建议"
    return (f"⏱ 数据 {ts:%m-%d %H:%M}（实时价/预估净值）；规则化输出，"
            f"历史验证不保证未来，非投资建议。")


def render_text(p: dict, brief_mode="advice") -> str:
    """将各段渲染为供调用方读取的纯文本。"""
    secs = build_sections(p, brief_mode)
    command = secs.pop() if secs and secs[-1].startswith("📝 成交后回填：") else ""
    return "\n".join([build_title(p, brief_mode), "━" * 18] +
                     [s.replace("**", "") for s in secs] +
                     ["", build_footer(p, brief_mode)] + ([command] if command else []))


def save_audit(cfg: dict, p: dict, now=None) -> int:
    """追加本地审计并返回当日连续盘前次数，不修改持仓或登记委托。"""
    from collector.nasdaq_collector import nasdaq_dir
    day = now or datetime.now()
    fp = nasdaq_dir(cfg) / "intraday" / f"{day:%Y-%m-%d}.json"
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        recs = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else []
        runs = 0
        if p.get("mode") == "premarket":
            runs = 1
            for previous in reversed(recs):
                if previous.get("mode") != "premarket":
                    break
                runs += 1
        buys = p.get("buys") or {}
        head = next((o for o in (buys.get("orders") or []) if o.get("target_price")), None)
        rec = {"mode": p.get("mode", "normal"), "premarket": p.get("premarket"), "ts": p.get("asof"), "premarket_runs": runs,
               "code": head.get("code") if head else None,
               "name": head.get("name") if head else None,
               "target": head.get("target_price") if head else None,
               "shares": head.get("add_shares", head.get("shares")) if head else None,
               "price": head.get("price") if head else None,
               "premium": head.get("premium") if head else None,
               "fillable": head.get("fillable") if head else None,
               "trend": buys.get("trend"), "paused_streak_days": buys.get("paused_streak_days"),
               "paused_reason": buys.get("paused_reason"),
               "base_shares": head.get("base_shares") if head else None,
               "base_amount": head.get("base_amount") if head else None,
               "add_shares": head.get("add_shares") if head else None,
               "add_amount": head.get("add_amount") if head else None,
               "target_premium": head.get("target_premium") if head else None,
               "fair": head.get("fair") if head else None,
               "sells": [{"code": s["code"],
                          "tranches": [{"kind": t["kind"], "side": t.get("side"),
                                        "price": t["target_price"],
                                        "shares": t["shares"]} for t in s["tranches"]]}
                         for s in (p.get("sells") or {}).get("positions") or []]}
        recs.append(rec)
        # 先完整写入再替换；原档损坏时保留它，不从空记录覆盖。
        with NamedTemporaryFile("w", dir=fp.parent, encoding="utf-8", delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                json.dump(recs, tmp, ensure_ascii=False, indent=1)
                tmp.close()
                staged.replace(fp)
            finally:
                staged.unlink(missing_ok=True)
        return runs
    except Exception as e:
        log.warning(f"盘中审计写入失败: {e}")
        return 0


def account_section(p, brief_mode="full"):
    from live.nasdaq_positions import status_text, investment_text
    rows = p.get("pool") or p.get("premium_table") or []
    quotes = []
    for row in rows:
        quote_at = row.get("quote_at")
        quote_date = row.get("quote_date", row.get("date"))
        if not quote_at and quote_date:
            quote_at = str(quote_date) + " " + str(row.get("quote_time", row.get("time")) or "收盘")
        nav_date = row.get("nav_date") or row.get("nav_valuation_date") or "未知"
        quotes.append(f"{row.get('code')} quote_at={quote_at or '未知'} / NAV真实估值日={nav_date}" + (f" / {row['quote_state']}" if row.get("quote_state") else ""))
    buys = p.get("buys") or p.get("dca") or {}
    cap = buys.get("strategy_cap_cny")
    quota = (f"账户策略市值硬额度: {cap if cap is not None else '未配置'} 元；"
             f"策略市值（敞口）: {(p.get('investment_display') or {}).get('market_value_cny', buys.get('strategy_market_value_cny', '未知'))} 元；"
             f"未决买入最大占用: {buys.get('submitted_pending_buy', '未知')} 元；仅约束新增买入")
    if buys.get("budget_overcommitted"):
        quota += "；⚠️ 已成交买入与未决占用超过当前获准日预算，暂停新增买入；须手工确认委托"
    if brief_mode == "advice":
        status = p.get("ledger_status") or {}
        line = status_text(status, compact=True) + f"；额度 {cap if cap is not None else '未配置'} 元；已用（策略市值） {(p.get('investment_display') or {}).get('market_value_cny', buys.get('strategy_market_value_cny', '未知'))} 元；未决占用 {buys.get('submitted_pending_buy', '未知')} 元；日预算已用 {buys.get('spent_today', '未知')} 元"
        if status.get("status") != "verified" or not status.get("coverage_through") or status.get("unresolved_intents"):
            line += "\n⚠️ 账本未核实或建议待确认：" + status_text(status)
        exposure = (p.get("investment_display") or {}).get("market_value_cny", buys.get("strategy_market_value_cny"))
        over_cap = cap is not None and exposure is not None and exposure + (buys.get("submitted_pending_buy") or 0) >= cap
        if over_cap or buys.get("budget_overcommitted") or (buys.get("account_remaining_cny") is not None and buys["account_remaining_cny"] <= 0):
            line += "\n⚠️ 额度异常：" + quota
        return line
    return ("**账本状态**\n" + status_text(p.get("ledger_status") or {}) + "\n" + quota +
            "\n" + investment_text(p.get("investment_display") or {}) +
            "\n峰值口径：建仓以来最高收盘价（盘中调用时含实时新高）" +
            "\n行情新鲜度（独立于账本）：" + ("; ".join(quotes) or "quote_at / NAV真实估值日未知"))


def configured_brief_mode(cfg):
    """配置缺省只给建议；渲染缺省 advice；共享细节函数保留 full 调用契约。"""
    mode = (cfg.get("nasdaq") or {}).get("brief_mode", "advice")
    if mode not in ("advice", "full"):
        raise ValueError("nasdaq.brief_mode 必须为 advice 或 full")
    return mode


def warning_sections(p):
    # notes 是运行/数据告警，全部保留；资讯性固定说明不进入 advice。
    risks = []
    informational_count = 0
    for r in p.get("risks") or []:
        if "全历史分位" in r:
            continue
        operational = any(k in r for k in ("失效", "失败", "未核实", "超限", "熔断", "未更新", "不可用", "额度"))
        if operational or informational_count < 3:
            risks.append(r)
            if not operational:
                informational_count += 1
    gate = (p.get("selection") or {}).get("gate") or p.get("gate") or {}
    if not risks and (gate.get("blocked") or gate.get("level") in ("高", "极高")):
        risks.append("买入溢价高于近期常态，请警惕溢价收缩风险")
    notes = list(p.get("notes") or [])
    snapshot = p.get("snapshot") or {}
    if snapshot.get("ok") is False:
        notes.append("数据失效：因子快照不可用 " + str(snapshot.get("error") or ""))
    buys = p.get("buys") or {}
    streak = int(buys.get("paused_streak_days", 0))
    if p.get("mode") == "premarket" and streak >= int(buys.get("pause_alert_days", 5)):
        notes.append(f"⚠️ 已连续 {streak} 个交易日未买入（熔断原因: {buys.get('paused_reason')}）")
    lines = [f"· {r}" for r in risks + notes]
    return ["**⚠️ 提示**\n" + "\n".join(lines)] if lines else []


def premarket_archive_path(cfg, p):
    from collector.nasdaq_collector import nasdaq_dir
    ts = pd.Timestamp(p.get("asof") or datetime.now())
    return nasdaq_dir(cfg) / "briefs" / f"premarket_{ts:%Y-%m-%d_%H%M}.txt"


def process_run(cfg, p, *, now=None, dry_run=False):
    """始终输出简报。预览不写入，正常运行按日归档以便复核。"""
    text = render_text(p, configured_brief_mode(cfg))
    print(text)
    if dry_run or cfg.get("_preview"):
        return

    runs = save_audit(cfg, p, now)
    if p.get("mode") != "premarket":
        return
    try:
        path = premarket_archive_path(cfg, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        log.warning(f"盘前本地档写入失败: {exc}")
    threshold = max(3, int(cfg.get("nasdaq", {}).get("intraday", {}).get("premarket_alert_runs", 3)))
    if runs >= threshold:
        print(f"⚠️ 行情源持续未更新（已连续 {runs} 次），本次没有 ETF 建议，请检查行情源。")
