"""盘中买入：底仓市价、低溢价限价加仓；卖出保留 ATR 分档。"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd

from common import setup_logger

log = setup_logger("strategy.nasdaq_intraday")

LOT = 100          # A股 ETF 最小交易单位(100 股 = 1 手)


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _round_lot(shares: float, lot: int = LOT) -> int:
    """向下取整到手(买入用: 宁少买不超预算)。"""
    return int(max(0, shares) // lot * lot)


def _round_lot_up(shares: float, lot: int = LOT) -> int:
    """向上取整到手；本函数不限制持仓，卖出调用处必须按共享剩余容量兜住。"""
    return int(-(-max(0.0, shares) // lot) * lot)


def premium_frame(snap_etf: pd.DataFrame, asof: Optional[str] = None) -> pd.DataFrame:
    """把实时快照转成 `select_etfs` 认得的溢价表(列名对齐日频口径)。

    复用 select_etfs 而不是另写一套选池: "谁便宜买谁"这条规则必须只有一份实现,
    否则盘中与日频会慢慢分叉出两套逻辑(这是最典型的量化系统腐化方式)。
    """
    if snap_etf is None or snap_etf.empty:
        return pd.DataFrame()
    today = pd.Timestamp(asof or datetime.now().strftime("%Y-%m-%d")).normalize()
    d = snap_etf.copy()
    d["date"] = today
    d["nav_stale_days"] = pd.to_datetime(d["nav_date"], errors="coerce") \
        .apply(lambda x: int((today - x).days) if pd.notna(x) else None)
    d["premium_src"] = "realtime"
    keep = ["date", "code", "name", "price", "nav", "nav_date", "nav_stale_days",
            "premium", "premium_src", "premium_pctile", "premium_pctile_all",
            "premium_anchor", "premium_sigma", "premium_z", "premium_regime_n"]
    return d[[c for c in keep if c in d.columns]]


# ------------------------------------------------------------------ 买入
def _enrich_selection(sel: dict, snap_etf: pd.DataFrame) -> dict:
    """把公平净值/溢价分位补进 select_etfs 的结果行。

    select_etfs 是日频口径的, 它只认 premium.parquet 里的列(price/nav/premium),
    不认实时层的 fair。盘中要定价就必须把 fair 合回来 —— 在【调用方】补, 而不是
    去改 select_etfs 的返回结构(那会影响日频简报的既有契约)。
    """
    if snap_etf is None or snap_etf.empty:
        return sel
    extra = {str(r["code"]): r for _, r in snap_etf.iterrows()}

    def _v(e, k):
        try:
            v = e.get(k)
            return None if pd.isna(v) else v
        except Exception:
            return None

    for key in ("picks", "buyable", "rejected", "all"):
        for row in sel.get(key) or []:
            e = extra.get(str(row.get("code")))
            if e is None:
                continue
            fv = _v(e, "fair")
            if fv is not None:
                row["fair"] = float(fv)
            row["premium_pctile"] = _v(e, "premium_pctile")
            row["premium_pctile_all"] = _v(e, "premium_pctile_all")
            row["nav_gap_days"] = _v(e, "nav_gap_days")
            row["fair_note"] = _v(e, "fair_note") or ""
    return sel


from strategy.nasdaq_strategy import buy_allowance, _ACCOUNT_UNSET


def build_buys(cfg: dict, snap: dict, sel: dict, snapf: dict,
               spent_today: float = 0.0, *, strategy_market_value_cny=0.0,
               submitted_pending_buy=0.0, strategy_cap_cny=_ACCOUNT_UNSET,
               allowed_codes=None) -> dict:
    """生成底仓市价和低溢价加仓限价计划。主推【溢价最低的那只】, 其余作为备选同列目标价。

    为什么主推一只而不是在 ≤3 只里平均分配: 配置候选池中的所有产品跟踪的是【同一个指数】,
    它们是替代品而不是互补品。同时买 3 只等于把同一份敞口拆成三份, 只多付了手续费,
    并没有分散风险。用户原本的意图("可选 ≤3 只, 避免溢价问题")也是"择一", 不是"都买"。
    其余候选仍然列出目标价, 供你按偏好或流动性替换。
    """
    if snap.get("mode") == "premarket":
        return {"orders": [], "strategy_market_value_cny": strategy_market_value_cny,
                "submitted_pending_buy": submitted_pending_buy,
                "note": "盘前情报，不出 ETF 买卖建议"}
    account = buy_allowance(cfg, strategy_market_value_cny=strategy_market_value_cny,
                            submitted_pending_buy=submitted_pending_buy, strategy_cap_cny=strategy_cap_cny)
    ic = (cfg.get("nasdaq", {}) or {}).get("intraday", {}) or {}
    dc = (cfg.get("nasdaq", {}) or {}).get("dca", {}) or {}
    from collector.nasdaq_collector import load_pool
    pool = load_pool(cfg)
    # 绝对阈值: 只在【拿不到 regime 历史】时用于定价, 或作为熔断线
    block = float(pool.get("premium_block", 0.03))
    hard = float(pool.get("buy_hard_halt", pool.get("premium_hard", 0.20)))

    # 无历史样本的盘中领先量只展示和累积；旧返回字段保留为零以兼容审计。
    beta = cap = 0.0
    daily_amount = float(dc.get("daily_amount", 4000))
    premium_cap = float(ic.get("premium_cap", hard))
    target_q = float(ic.get("target_q", -0.5))        # 目标 = anchor − 0.5σ
    gap_cap = float(ic.get("gap_cap", 0.015))         # 可成交带宽(pp)
    tier2_q = float(ic.get("tier2_q", -1.0))
    tier2_gap = float(ic.get("tier2_gap_cap", 0.03))
    from strategy.nasdaq_trend_state import trend_state, COMPONENTS
    trend = snap.get("trend") or (trend_state(cfg, snap["asof"], snapshot=snapf)
                                  if snap.get("asof") else
                                  {"score": 0.0, "components": dict.fromkeys(COMPONENTS), "n_components": 0})
    trend_score = _clip(float(trend["score"]), -1, 1)
    chase = _clip(float(ic.get("trend_chase", 0.8)), 0, 1)
    gap_eff = gap_cap * (1 - chase * max(trend_score, 0))

    tilt = 0.0

    from strategy.nasdaq_strategy import buy_selection, lt2_allowed
    preference = buy_selection(cfg, sel.get("all", sel.get("picks") or []),
                               strategy_market_value_cny=strategy_market_value_cny,
                               submitted_pending_buy=submitted_pending_buy,
                               strategy_cap_cny=account["strategy_cap_cny"],
                               allowed_codes=allowed_codes)
    chosen = preference["selected"]
    rows = list(sel.get("picks") or [])
    if chosen and not any(r["code"] == chosen["code"] for r in rows):
        rows = ([chosen] + rows)[:int(pool.get("max_select", 3))]
    counts = dict(sel.get("counts", {}), buyable=len(preference["buyable"]),
                  base_buyable=len(preference["buyable"]), add_buyable=len(preference["add_buyable"]), display=len(rows))
    if not rows:
        return {**account, "preference": preference, "chosen": chosen, "counts": counts, "picks": rows, "orders": [], "alternates": [], "budget_premium": None,
                "nq_tilt": round(tilt, 5), "trend": trend, "paused_streak_days": 0,
                "pause_alert_days": int(ic.get("pause_alert_days", 5)),
                "note": "无跟踪标的(溢价数据缺失)"}

    def _target_prem(r: dict, q: float, gap: float):
        """单只 ETF 的目标溢价(不含期指微调)。返回 (溢价, 口径来源)。"""
        a, sd, cur = r.get("premium_anchor"), r.get("premium_sigma"), r.get("premium")
        if a is not None and sd is not None and float(sd) > 0:
            tp = float(a) + q * float(sd)
            if cur is not None:
                # 可成交带宽: 无论 regime 怎么算, 挂单价距当时溢价不超过 gap
                tp = max(tp, float(cur) - gap)
            return tp, "regime"
        # 退路: 没有 regime 历史 → 用旧绝对阈值, 并在简报里如实标注
        return float(block), "fallback"

    # ---- 先给每只定价(目标买入价与"能否成交")
    priced = []
    for r in rows:
        fair, price, prem = r.get("fair"), r.get("price"), r.get("premium")
        if not fair or not price:
            priced.append({"code": r.get("code"), "name": r.get("name"), "price": price,
                           "fair": fair, "premium": prem, "target_price": None,
                           "fillable": False,
                           "reason": "缺公平净值或实时价, 无法定价(检查净值接口/停牌)"})
            continue
        tp_raw, tp_src = _target_prem(r, target_q, gap_eff)
        t2_raw, _ = _target_prem(r, tier2_q, tier2_gap * (1 - chase * max(trend_score, 0)))
        # 溢价先取整再参与定价: 简报里同时展示「目标溢价」和「目标买入价」,
        # 两个公开数字必须能相乘验算(fair × (1+溢价) == 目标价), 否则看起来像算错了。
        budget_prem = round(tp_raw + tilt, 4)
        cheap_prem = round(t2_raw + tilt, 4)
        # 用【取整后】的公平净值去乘 —— 同上, 两个公开数字必须能对上。
        fair_r = round(float(fair), 4)
        target = round(fair_r * (1.0 + budget_prem), 4)
        over_cap = prem is not None and float(prem) > premium_cap
        priced.append({
            "code": r.get("code"), "name": r.get("name"), "price": price,
            "fair": fair_r, "premium": prem,
            "premium_pctile": r.get("premium_pctile"),
            "premium_pctile_all": r.get("premium_pctile_all"),
            "premium_anchor": r.get("premium_anchor"),
            "premium_sigma": r.get("premium_sigma"),
            "premium_z": r.get("premium_z"),
            "premium_regime_n": r.get("premium_regime_n"),
            "target_premium_src": tp_src,
            "nav_date": r.get("nav_date"), "nav_stale_days": r.get("nav_stale_days"),
            "fair_note": r.get("fair_note", ""),
            "target_price": target, "target_premium": budget_prem,
            "fillable": bool(price <= target) and not over_cap,
            "gap_pct": round(target / price - 1.0, 5),
            "tier2_price": round(fair_r * (1.0 + cheap_prem), 4),
            "tier2_premium": cheap_prem,
            "over_cap": bool(over_cap),
        })

    scoped = {str(c).strip().zfill(6) for c in (allowed_codes or [])}
    in_scope = [x for x in priced if str(x.get("code")).zfill(6) in scoped] if scoped else []
    head = next((x for x in priced if chosen and x["code"] == chosen["code"]
                 and x.get("target_price") is not None), None)
    if chosen is None:
        # 全停时仍保留零股参考价；它不是选中标的，也不允许下单。
        # 有买入作用域时参考价必须也落在作用域内，否则简报会展示别只 ETF 的价。
        head = next((x for x in (in_scope if scoped else priced)
                     if x.get("target_price") is not None), None)
    mult_info = None
    total_budget = 0.0
    orders, alts = [], []
    reason = None
    if chosen is None:
        if scoped and not in_scope:
            # 作用域内的标的当日没有可用报价(缺价/stale)。必须说清是【作用域】问题,
            # 不能笼统报成 "premium_over_z" —— #6b/#6d 的教训就是原因写错会把人带偏。
            reason = "buy_scope_unavailable"
        else:
            reason = "premium_over_cap" if all(x.get("over_cap") for x in priced) else "premium_over_z"
    if head:
        rg = {"anchor": head.get("premium_anchor"), "sigma": head.get("premium_sigma"),
              "z": head.get("premium_z"), "n": head.get("premium_regime_n")}
        # 超跌倍率也只用已完成的数据，复用 dca_multiplier 的 base × oversold。
        from strategy.nasdaq_strategy import _oversold_depth
        od, dd = (_oversold_depth(cfg, asof=snap["asof"]) if snap.get("asof")
                  else _oversold_depth(cfg))
        kw = {"oversold_depth": dd, "oversold_boost": 1 + .5 * od}
        legacy = dc.get("z_gate_scope", "l2") == "all"
        mult_info = dca_multiplier_for(cfg, snapf, head.get("premium"), regime=rg,
                                       premium_factor_override=1.0 if legacy else None, **kw)
        z = head.get("premium_z")
        if head["over_cap"]:
            reason = "premium_over_cap"
        elif legacy and not lt2_allowed(cfg, head):
            reason = "premium_over_z"
        else:
            reason = reason or mult_info.get("paused_reason")
        mult_base = mult_info["mult"]
        base_budget = daily_amount * float(ic.get("base_frac", .6)) * mult_base
        cheap = lt2_allowed(cfg, head) and z is not None and z < float(ic.get("z_add_threshold", 0.0))
        add_budget = daily_amount * float(ic.get("add_frac", .4)) * _clip(-z / 2, 0, 1) if cheap else 0.0
        if account["account_reason"] in ("strategy_cap_reached", "strategy_market_value_unavailable"):
            reason = account["account_reason"]
        if reason:
            base_budget = add_budget = 0.0
        # 先夹逼完整当日计划；已成交金额随后扣除，不能被下限重新补回。
        bs = _round_lot(base_budget / head["price"])
        ads = _round_lot(add_budget / head["target_price"])
        share_min = int(ic.get("share_min", 600))
        share_max = int(ic.get("share_max", 3000))
        if not (0 <= share_min <= share_max and share_min % LOT == share_max % LOT == 0):
            raise ValueError("share_min/share_max 必须有序、非负且为100的整数倍")
        floor_applied = False
        if reason:
            bs = ads = 0
        else:
            if bs + ads < share_min:
                bs += share_min - bs - ads
                floor_applied = True
            if bs > share_max:
                bs, ads = share_max, 0
            elif bs + ads > share_max:
                ads = share_max - bs
        base_budget = bs * head["price"]
        add_budget = ads * head["target_price"]
        total_budget = round(base_budget + add_budget, 2)
        spent = max(0.0, float(spent_today or 0))
        consumed = spent + submitted_pending_buy
        base_left = max(0.0, base_budget - consumed)
        add_left = max(0.0, add_budget - max(0.0, consumed - base_budget))
        # 账户额度最后夹逼，不得再被股数下限补回。
        remaining = account["account_remaining_cny"]
        account_limited = remaining is not None and remaining < base_left + add_left
        if remaining is not None:
            base_left = min(base_left, remaining)
            add_left = min(add_left, max(0.0, remaining - base_left))
        bs = _round_lot(round(base_left / head["price"], 10))
        ads = _round_lot(round(add_left / head["target_price"], 10))
        # 第二档为加仓的替代限价，数量也受同一总股数上限约束。
        t2s = min(ads, _round_lot(add_left / head["tier2_price"]))
        if not reason:
            if consumed >= total_budget and total_budget > 0:
                reason = "budget_used"
            elif mult_base <= 0 and not cheap:
                reason = "mult_zero"
            elif not lt2_allowed(cfg, head):
                reason = "add_over_z"
            elif not cheap:
                reason = "premium_not_cheap"
        if account["account_reason"] in ("strategy_cap_reached", "strategy_market_value_unavailable"):
            reason = account["account_reason"]
        elif account_limited and bs + ads == 0:
            reason = "strategy_cap_reached"
        head.update(lt2_allowed=lt2_allowed(cfg, head), account_limited=account_limited, base_shares=bs, base_price=head["price"], base_amount=round(bs * head["price"], 2),
                    base_order_type="market", base_fillable=bs > 0,
                    add_budget_cny=round(add_budget, 2),
                    add_shares=ads, add_amount=round(ads * head["target_price"], 2),
                    add_order_type="limit", add_fillable=ads > 0 and head["price"] <= head["target_price"],
                    target_px_add=head["target_price"],
                    target_premium_add=head["target_premium"], gap_cap_eff=gap_eff,
                    shares=bs + ads, amount=round(bs * head["price"] + ads * head["target_price"], 2),
                    tier2_shares=t2s, tier2_alternative=True, floor_applied=floor_applied,
                    budget_total=total_budget, budget_left=round(bs * head["price"] + ads * head["target_price"], 2),
                    paused_reason=reason, spent_today=spent, priority="primary",
                    reason=reason or "底仓按市价；加仓限价择一档执行")
        orders.append(head)
    for x in priced:
        if x is not head:
            x.update(shares=0, base_shares=0, add_shares=0, priority="alternate")
            alts.append(x)
    streak = update_pause_streak(cfg, snap.get("asof"), reason) if rows else 0
    return {**account, "preference": preference, "counts": counts, "chosen": chosen, "picks": rows, "orders": orders, "alternates": alts, "trend": trend,
            "gap_cap_eff": gap_eff, "paused_reason": reason, "paused_streak_days": streak,
            "pause_alert_days": int(ic.get("pause_alert_days", 5)),
            "budget_premium": head.get("target_premium") if head else None,
            "nq_tilt": round(tilt, 5), "nq_tilt_beta": beta, "nq_tilt_cap": cap,
            "mult": mult_info, "budget_total": total_budget, "mult_budget": total_budget,
            "filled_gross_buy": spent_today, "admitted_budget": total_budget,
            "budget_overcommitted": spent_today + submitted_pending_buy > total_budget,
            "spent_today": round(float(spent_today or 0), 2), "note": "底仓集合为空（数据、绝对熔断或账户额度约束）" if chosen is None else ""}


def update_pause_streak(cfg, asof, reason):
    """同日幂等；相邻 A 股交易日连续熔断计数，历史复算不覆盖当前状态。"""
    import json
    from collector.nasdaq_collector import nasdaq_dir
    if asof is None:
        return 0
    day = pd.Timestamp(asof).normalize()
    from strategy.nasdaq_factors import _a_share_dates
    fp = nasdaq_dir(cfg) / "state" / "pause_streak.json"
    try:
        st = json.loads(fp.read_text()) if fp.exists() else {}
    except (ValueError, OSError):
        st = {}
    dates = pd.DatetimeIndex(_a_share_dates(cfg)).normalize()
    if day not in dates:
        if len(dates) and day <= dates[-1]:
            return 0
        if cfg.get("_preview"):
            # 本地预览不能联网补齐交易日历或推进连续天数。
            return int(st.get("paused_streak_days", 0)) if st.get("date") == str(day.date()) else 0
        # 日线尚未落盘时用既有交易日历补足（包括中美长假）。
        from collector.aux_collector import get_trade_dates
        start = str(dates[-1].date()) if len(dates) else str(day.date())
        try:
            extra = pd.DatetimeIndex(get_trade_dates(start=start, end=str(day.date())))
        except Exception as e:
            log.warning(f"暂停计数无法确认交易日历，保留原状态: {e}")
            return int(st.get("paused_streak_days", 0))
        dates = dates.union(extra).sort_values()
        if day not in dates:
            return 0
    prev = pd.Timestamp(st["date"]) if st.get("date") else None
    if prev is not None and day < prev:
        return 0
    paused = reason in ("premium_over_cap", "premium_over_z")
    earlier = dates[dates < day]
    adjacent = prev is not None and len(earlier) and prev == earlier[-1]
    if not paused:
        n = 0
    elif prev == day:
        n = max(1, int(st.get("paused_streak_days", 0)))
    else:
        n = int(st.get("paused_streak_days", 0)) + 1 if adjacent else 1
    if cfg.get("_preview"):
        return n
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(".tmp")
    tmp.write_text(json.dumps({"date": str(day.date()), "paused_streak_days": n,
                               "paused_reason": reason}, ensure_ascii=False))
    tmp.replace(fp)
    return n


def dca_multiplier_for(cfg: dict, snapf: dict, premium: float, **kw) -> dict:
    """薄封装, 便于测试与统一入口。"""
    from strategy.nasdaq_strategy import dca_multiplier
    return dca_multiplier(cfg, snapf, premium=premium, **kw)


# ------------------------------------------------------------------ 卖出
def executable_exit_shares(group: dict, kind: str, confirmed_remaining: int,
                           reserved_shares: Optional[int] = None, filled_shares: int = 0) -> int:
    """退出组数量协调：余仓取自已确认成交，活动委托占用须撤单释放。

    filled_shares 是该档已确认成交股数（防止部分成交后重复触发超出档位）。
    """
    reserved_shares = group.get("reserved_shares", 0) if reserved_shares is None else reserved_shares
    if "sellable_shares" in group:
        known_sellable = group["sellable_shares"]
        if known_sellable is None:
            return 0
        confirmed_remaining = min(confirmed_remaining, known_sellable)
        reserved_shares = min(reserved_shares, confirmed_remaining)
    for v in (confirmed_remaining, reserved_shares, filled_shares):
        if type(v) is not int or v < 0:
            raise ValueError("余仓、占用和已成交必须为非负整数")
    if confirmed_remaining > group["shares"] or reserved_shares > confirmed_remaining:
        raise ValueError("余仓或委托占用超过已确认持仓")
    t = next(t for t in group["tranches"] if t["kind"] == kind)
    available = confirmed_remaining - reserved_shares
    return available if t["quantity_rule"] == "all_confirmed_remaining" else min(
        available, max(0, t["nominal_shares"] - filled_shares))


def build_sells(cfg: dict, snap_etf: pd.DataFrame, holdings: List[dict],
                buys: Optional[dict] = None, asof: Optional[str] = None) -> dict:
    """生成互斥退出组: ATR 条件止盈 + 全余仓止损 + 可选溢价卖出政策。

    buys: 买入计划(仅用于空仓时算"若建仓"的参考止盈位, 让它挂在真实的目标价上)。
    """
    if snap_etf is not None and "quote_state" in snap_etf.columns:
        snap_etf = snap_etf[snap_etf["quote_state"] == "fresh"]
        codes = set(snap_etf["code"])
        holdings = [h for h in holdings if h["code"] in codes]
    sw = (cfg.get("nasdaq", {}) or {}).get("swing", {}) or {}
    from collector.nasdaq_collector import load_pool
    policy = load_pool(cfg).get("premium_exit_policy", {}) or {}
    enabled = bool(policy.get("enabled", False))
    hard = policy.get("threshold")
    if enabled and (hard is None or not np.isfinite(float(hard))):
        raise ValueError("启用 premium_exit_policy 必须显式配置有限 threshold")
    tp_mults = list(sw.get("tp_atr_mult", [3.0, 6.0]))
    tp_fracs = list(sw.get("tp_frac", [0.4, 0.3]))
    trail_mult = float(sw.get("trail_mult", 5.0))
    # 保护性退出口径：atr_trail(峰值−k×ATR) / cost_floor(成本×(1+pct))。
    # 用户 2026-10-20：「除非跌 10 个点，否则纳指不考虑清仓」—— 定投核心仓用峰值移动止损
    # 会被正常波动震出（实测距现价只剩 1.6%），所以切成成本线口径。
    stop_mode = str(sw.get("protective_stop_mode", "atr_trail") or "atr_trail").strip().lower()
    if stop_mode not in ("atr_trail", "cost_floor"):
        raise ValueError(f"protective_stop_mode 只能是 atr_trail / cost_floor，收到 {stop_mode!r}")
    cost_stop_pct = float(sw.get("cost_stop_pct", -0.10))
    if stop_mode == "cost_floor" and not (-1.0 < cost_stop_pct < 0):
        raise ValueError("cost_stop_pct 必须 ∈(-1, 0)，例如 -0.10")
    trim_frac = float(policy.get("fraction", 0.0))
    if enabled and not 0 < trim_frac <= 1:
        raise ValueError("启用 premium_exit_policy 必须配置 fraction ∈(0,1]")

    live = {}
    if snap_etf is not None and not snap_etf.empty:
        live = {r["code"]: r for _, r in snap_etf.iterrows()}

    out, notes = [], []
    for h in holdings:
        code = h["code"]
        r = live.get(code)
        px = float(r["price"]) if r is not None else None
        prem = float(r["premium"]) if r is not None and r.get("premium") is not None else None
        pctile = r.get("premium_pctile") if r is not None else None
        try:
            from strategy.nasdaq_strategy import trend_frame
            d = trend_frame(cfg, code, asof=asof) if asof else trend_frame(cfg, code)
            atr = None
            if d is not None and not d.empty and "atr" in d.columns:
                s = d["atr"].dropna()
                atr = float(s.iloc[-1]) if not s.empty else None
        except Exception as e:
            atr, d = None, None
            notes.append(f"{code} ATR 计算失败({str(e)[:40]}), 改用百分比档位")
        if px is None:
            try:
                c = d["close"].dropna()
                px = float(c.iloc[-1]) if c is not None and not c.empty else None
            except Exception:
                px = None
        if px is None:
            notes.append(f"{code} 无可用价格, 退出条件待行情核实")
            out.append({**h, "pnl_pct": None, "tranches": [], "reason": "行情缺失，退出条件待核实"})
            continue

        entry = float(h["avg_cost"])
        peak = max(float(h.get("peak") or px), px)
        shares = int(h["shares"])
        use_atr = atr if (atr and np.isfinite(atr) and atr > 0) else None
        protect_atr = use_atr or px * .02
        if use_atr is None:
            notes.append(f"{code} ATR 缺失，保护性移动止损使用现价 2% 的参考波幅")
        name = (r.get("name") if r is not None else None) or h.get("name") or code

        # 分配优先级: 先预留一手移动止损(不足一手则保留全部)，再溢价减仓，
        # 最后按配置顺序分配止盈。容量不足时省略后续止盈，余量全部归止损。
        # 减仓/止盈仅分配整手；每档共同消费剩余容量，向上取整不能突破持仓上限。
        trip = enabled and entry > 0 and prem is not None and prem >= float(hard)
        protection = min(LOT, shares)
        capacity = _round_lot(shares - protection)
        trim_sh = min(capacity, _round_lot_up(min(capacity, max(0.0, shares * trim_frac)))) if trip else 0
        remain = shares - trim_sh
        tp_capacity = _round_lot(remain - protection)
        tranches = []
        if entry <= 0:
            notes.append(f"{code} 摊薄成本非正(已回本)，仅保留保护性移动止损")
        used = 0
        for k, (mult_, frac) in enumerate(zip(tp_mults, tp_fracs)):
            if entry <= 0 or not use_atr:
                break
            available = tp_capacity - used
            sh = min(available, _round_lot_up(min(available, max(0.0, remain * float(frac)))))
            if sh <= 0:
                continue
            tgt = round(entry + float(mult_) * use_atr, 4)
            used += sh
            tranches.append({
                "kind": f"止盈{k + 1}", "side": "above", "target_price": tgt, "shares": sh,
                "atr_mult": float(mult_), "frac": round(float(frac) * remain / shares, 4),
                "dist_pct": round(tgt / px - 1.0, 5), "hit": bool(tgt <= px),
                "protective": False,
                "reason": f"成本 {entry:.4f} + {float(mult_):.0f}×ATR({use_atr:.4f})",
            })
        rem_trail = remain - used
        if trip and trim_sh > 0:
            tranches.append({
                "kind": "溢价减仓", "side": "now", "target_price": round(px, 4),
                "shares": trim_sh, "frac": trim_frac,
                "dist_pct": 0.0, "hit": True, "protective": True,
                "pctile": pctile,
                "reason": (f"实时溢价 {prem:.1%} ≥ 警戒线 {hard:.0%}"
                           + (f"(历史 {pctile:.0%} 分位)" if isinstance(pctile, float) else "")
                           + " —— 溢价收缩风险，按已启用的卖出政策减仓"),
            })
        if stop_mode == "cost_floor" and entry > 0:
            # 成本线口径：不随峰值上移，只有真亏到 cost_stop_pct 才保护性退出。
            trail = round(entry * (1.0 + cost_stop_pct), 4)
            trail_basis = "cost"
            trail_reason = (f"成本 {entry:.4f} × (1{cost_stop_pct:+.0%}) = {trail:.4f}；"
                            f"亏损达 {abs(cost_stop_pct):.0%} 才保护性清仓（不随峰值上移，避免定投期被波动震出）")
            atr_mult_out = None
        else:
            trail = round(peak - trail_mult * protect_atr, 4)
            trail_basis = "peak_atr"
            trail_reason = f"峰值 {peak:.4f} − {trail_mult:.0f}×{'ATR' if use_atr else '参考波幅'}({protect_atr:.4f}); 止损覆盖触发时全部已确认可卖余仓"
            atr_mult_out = trail_mult
        if trail is not None and rem_trail > 0:
            tranches.append({
                # side="below": 触发条件是【跌破】(当日最低 ≤ 目标), 与止盈的"涨到"相反。
                # 盘后检验必须按这个方向比较, 否则"最高价 ≥ 止损价"恒为真 → 止损永远显示已触发。
                # kind 仍叫「移动止损」是历史命名（executable_exit_shares / 简报 / 黄金快照都按它索引），
                # 是否真的"移动"由 basis 决定 —— 别用名字推断行为。
                "kind": "移动止损", "side": "below", "target_price": trail, "shares": shares,
                "atr_mult": atr_mult_out, "basis": trail_basis, "frac": 1.0,
                "dist_pct": round(trail / px - 1.0, 5), "hit": bool(trail >= px),
                "protective": True,
                "reason": trail_reason,
            })
        for t in tranches:
            t["nominal_shares"] = t["shares"]
            t["allocation_shares"] = rem_trail if t["kind"] == "移动止损" else t["shares"]
            t["quantity_rule"] = "all_confirmed_remaining" if t["kind"] == "移动止损" else "min_nominal_remaining"
            t["exit_group"] = code
        execution = {"reserved_shares": h.get("reserved_shares", 0)}
        if "sellable_shares" in h:
            execution["sellable_shares"] = h["sellable_shares"]
        # allocation_shares 仅用于静态容量核对；所有档位必须经退出组协调执行。
        out.append({
            **execution, "code": code, "name": name, "shares": shares,
            "avg_cost": entry, "peak": peak, "price": px, "premium": prem,
            "atr": use_atr, "pnl_pct": round(px / entry - 1.0, 5) if entry > 0 else None,
            "tranches": tranches, "total_sell": shares,
            "execution_protocol": {
                "mode": "sequenced_shared_inventory", "independent_orders_allowed": False,
                "description": "按触价顺序执行；后触发档按已成交后的余量重算；任一路径累计成交不超过已确认持仓。并发触发必须串行确认成交，禁止独立挂出全部档位。",
                "partial_fill_rule": "只扣除已确认成交股数；未成交委托占用须先撤销并确认释放，再执行后续档位",
            },
            "protection_scope": {"quantity_basis": "all_confirmed_remaining", "nominal_shares": shares,
                                 "description": "止损覆盖触发时全部已确认可卖余仓，包括未成交止盈意图的股数"},
        })

    ref = None
    if not out:
        head = next((x for x in ((buys or {}).get("orders") or [])
                     if x.get("target_price") and x.get("shares")), None)
        ref = _entry_reference(cfg, snap_etf,
                               entry=head.get("target_price") if head else None,
                               code_hint=head.get("code") if head else None, asof=asof)
    return {"positions": out, "notes": notes, "reference": ref}


def _entry_reference(cfg: dict, snap_etf: pd.DataFrame,
                     entry: Optional[float] = None,
                     code_hint: Optional[str] = None, asof: Optional[str] = None) -> Optional[dict]:
    """空仓时: 给出"若按今日目标价建仓, 止盈/止损挂在哪"。

    入场价优先用买入计划里的【目标买入价】而不是现价 —— 否则参考止盈会挂在
    一个你根本不会成交的价格上(现价高溢价时目标价要低 5%+, 差得很多)。
    """
    if snap_etf is None or snap_etf.empty:
        return None
    sw = (cfg.get("nasdaq", {}) or {}).get("swing", {}) or {}
    tp_mults = list(sw.get("tp_atr_mult", [3.0, 6.0]))
    trail_mult = float(sw.get("trail_mult", 5.0))
    row = None
    if code_hint:
        row = next((r for _, r in snap_etf.iterrows() if r["code"] == code_hint), None)
    if row is None:
        row = min((r for _, r in snap_etf.iterrows() if r.get("premium") is not None),
                  key=lambda r: r["premium"], default=None)
    if row is None:
        return None
    code = row["code"]
    try:
        from strategy.nasdaq_strategy import trend_frame
        d = trend_frame(cfg, code, asof=asof) if asof else trend_frame(cfg, code)
        atr = None
        if d is not None and not d.empty and "atr" in d.columns:
            s = d["atr"].dropna()
            atr = float(s.iloc[-1]) if not s.empty else None
    except Exception:
        atr = None
    if not atr or atr <= 0:
        return None
    ent = float(entry if entry else row["price"])
    mode = str(sw.get("protective_stop_mode", "atr_trail") or "atr_trail").strip().lower()
    pct = float(sw.get("cost_stop_pct", -0.10))
    if mode == "cost_floor":
        stop = {"kind": "移动止损", "price": round(ent * (1.0 + pct), 4),
                "dist_pct": round(pct, 5), "basis": "cost"}
    else:
        stop = {"kind": "移动止损", "price": round(ent - trail_mult * atr, 4),
                "dist_pct": round(-trail_mult * atr / ent, 5), "basis": "peak_atr"}
    return {"code": code, "name": row.get("name", ""), "assumed_entry": round(ent, 4),
            "atr": atr, "premium": row.get("premium"),
            "based_on": "今日目标买入价" if entry else "现价(未定价时的兜底)",
            "targets": [{"kind": f"止盈{k + 1}", "price": round(ent + m * atr, 4),
                         "dist_pct": round(m * atr / ent, 5)}
                        for k, m in enumerate(tp_mults)]
            + [stop]}


# ------------------------------------------------------------------ 主入口
def plan(cfg: dict, snap: Optional[dict] = None, strict: bool = True,
         allowed_codes=None) -> dict:
    """产出盘中完整指令。snap=None 时自行采一次实时快照。"""
    from collector.nasdaq_realtime import snapshot as rt_snapshot
    from live import nasdaq_positions as posmod
    from strategy.nasdaq_factors import latest_snapshot
    from strategy.nasdaq_strategy import select_etfs

    st = posmod.load(cfg)
    confirmed_holdings = posmod.holdings(cfg, st)
    notes: List[str] = []
    if snap is None:
        snap = rt_snapshot(cfg, save=not cfg.get("_preview"))
    notes += list(snap.get("notes") or [])

    from collector.nasdaq_realtime import quote_freshness
    etf = snap.get("etf")
    etf = etf.copy() if etf is not None else pd.DataFrame()
    threshold = (cfg.get("nasdaq", {}).get("intraday") or {}).get("quote_fresh_after", "10:30")
    for idx, row in etf.iterrows():
        q = quote_freshness(row, now=snap.get("asof"), fresh_after=threshold)
        declared = row.get("quote_state")
        if declared is not None and pd.notna(declared) and declared != "fresh" and q["state"] == "fresh":
            q = {"state": declared, "reason": row.get("quote_stale_reason") or "采集层标记为未更新"}
        etf.loc[idx, "quote_state"] = q["state"]
        etf.loc[idx, "quote_stale_reason"] = q["reason"]
    fresh = etf[etf["quote_state"] == "fresh"].copy() if not etf.empty else etf.copy()
    premarket = fresh.empty
    # 账户敞口独立估值：stale 持仓用已完成日线收盘估值，不用于 ETF 选池/定价。
    # 缺少可核实估值时保留 None，不凭成本制造市值。
    valuation = fresh.to_dict("records")
    from collector.nasdaq_collector import load_etf_daily
    fresh_codes = set(fresh.get("code", []))
    day = str(pd.Timestamp(snap.get("asof") or datetime.now()).date())
    for h in confirmed_holdings:
        if h["code"] in fresh_codes:
            continue
        daily = load_etf_daily(cfg, h["code"])
        if daily is not None and not daily.empty:
            completed = daily[pd.to_datetime(daily["date"]) < pd.Timestamp(day)]
            if not completed.empty:
                valuation.append({"code": h["code"], "price": float(completed.sort_values("date").iloc[-1]["close"])})
                notes.append(f"{h['code']} 报价未更新：仅用前一交易日收盘估算账户敞口，排除 ETF 决策")
    snapf = latest_snapshot(cfg, strict=strict)
    if not snapf.get("ok"):
        notes.append(f"因子快照不可用: {snapf.get('error')}")

    constraints = posmod.account_constraints(cfg, st, valuation)
    sel = {"all": [], "picks": [], "gate": {}} if premarket else select_etfs(cfg, premium_frame(fresh, asof=snap.get("asof")), holdings=confirmed_holdings, allowed_codes=allowed_codes, **constraints,
                      asof=str(pd.Timestamp(snap.get("asof") or datetime.now()).date()))
    sel = _enrich_selection(sel, fresh)
    if not premarket and not sel.get("all"):
        notes.append("选池为空(溢价数据缺失)")

    # 今日已买金额(整个池子合计) —— 防止每次生成简报都重复计算买入额度
    tod = posmod.today_orders(cfg, st=st)
    spent = sum(float(v.get("buy_amount", 0.0)) for v in tod.values())
    st = posmod.refresh_peak(cfg, st=st, asof=str(pd.Timestamp(snap.get("asof") or datetime.now()).date()),
                            live={r["code"]: r["price"] for _, r in fresh.iterrows()}
                            if not fresh.empty else None,
                            save_it=not cfg.get("_preview"))
    holds = posmod.holdings(cfg, st)

    constraints = posmod.account_constraints(cfg, st, valuation)
    if premarket:
        # 额度照常展示，但盘前不调用执行计划，不因估值缺口归零。
        allowance = buy_allowance(cfg, **constraints)
        allowance.pop("account_reason", None)
        if constraints["strategy_market_value_cny"] is None:
            allowance["account_remaining_cny"] = None  # 未知额度，不冒充归零
        buys = {**constraints, **allowance, "orders": [], "spent_today": round(spent, 2),
                "note": "盘前情报：等待新鲜 ETF 报价，不出买卖建议"}
        sells = {"positions": [], "notes": [], "reference": None}
    else:
        buys = build_buys(cfg, {**snap, "etf": fresh}, sel, snapf, spent_today=spent,
                          allowed_codes=allowed_codes, **constraints)
        sells = build_sells(cfg, fresh, [h for h in holds if h["code"] in fresh_codes],
                            buys=buys, asof=day)

    # 风险/降级提示(如实, 不粉饰)
    gate = sel.get("gate") or {}
    risks = []
    if gate.get("level") in ("极高", "高"):
        z_lo = gate.get("premium_z_min")
        risks.append(
            f"全池最低溢价 {gate.get('premium_min', 0):.1%}({gate.get('level')})"
            + (f", z 最低 {z_lo:+.2f}σ, 高于自身近 60 日常态" if z_lo is not None else "")
            + "；买入价已按 regime 锚适度下调, 但请注意: 持续高溢价是【regime 不是"
              "一次性成本】, 它只在买卖两端的差价里体现 —— 真正该防的是退出时溢价塌陷")
    # 全历史分位的口径陷阱要说清楚, 否则"99 分位"会反复误导决策
    allp = [r.get("premium_pctile_all") for r in (sel.get("picks") or [])
            if r.get("premium_pctile_all") is not None]
    if allp and min(allp) >= 0.9:
        risks.append("全历史分位 ≈99% 是【旧 regime 造成的假象】: 2014-2023 溢价中位仅 0.4%, "
                     "该分位不代表当前贵贱。决策请看上面的近 60 日 z 值")
    if etf is not None and not etf.empty:
        stale = pd.to_numeric(etf.get("nav_stale_days", pd.Series(dtype=float)), errors="coerce").max()
        if pd.notna(stale) and stale >= 3:
            risks.append(f"最新公布净值已 {int(stale)} 天未更新(长假/QDII 披露延迟), "
                         f"公平净值靠指数推平, 精度下降")
    notes_for_risks = list(dict.fromkeys(notes))

    return {
        "mode": "premarket" if premarket else "normal",
        "premarket": {"futures": (snap["futures"].to_dict("records")
                                   if snap.get("futures") is not None else []),
                      "nq_lead": (snap.get("lead") or {}).get("nq_lead"),
                      "nq_lead_daily": (snap.get("lead") or {}).get("nq_lead_daily"),
                      "reference_premiums": etf.to_dict("records"),
                      "reference_note": "报价未更新（对 T-1 收盘），该溢价仅反映隔夜美股变动对溢价的影响，不据以决策"} if premarket else None,
        "asof": snap.get("asof"),
        "pool": etf.to_dict("records") if etf is not None and not etf.empty else [],
        "futures": (snap.get("futures").to_dict("records")
                    if snap.get("futures") is not None and not snap["futures"].empty else []),
        "lead": snap.get("lead") or {},
        "factor": {"score": snapf.get("score"), "score_dca": snapf.get("score_dca"),
                   "asof": snapf.get("asof")},
        "gate": gate,
        "buys": buys,
        "sells": sells,
        "positions": holds,
        "ledger_status": posmod.ledger_status(cfg, st),
        "investment_display": posmod.investment_display(st, constraints["strategy_market_value_cny"]),
        "spent_today": round(spent, 2),
        "risks": risks,
        "notes": notes_for_risks,
    }
