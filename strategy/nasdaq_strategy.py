"""纳指双策略 —— ①每日定投  ②趋势交易。

【策略哲学: 两个钱包, 两套逻辑, 不许互相污染】
  · 定投钱包: 目标是"持续在场", 靠时间而非预测赚钱。因子只用来调【节奏】(倍率),
    不做方向判断 —— 每天该投多少, 而不是今天该不该在场。逆向加码、溢价减仓。
  · 趋势钱包: 目标是"截断亏损、让利润奔跑", 靠规则而非情绪。因子只用来【否决】坏信号,
    不做择时加减仓 —— 趋势策略一旦开始每天微调仓位, 就退化成噪声交易了。

【头号风险: QDII 溢价 —— 这不是理论风险】
  跨境 ETF 因额度/外汇管制, 申赎套利失效, 溢价可以长期维持在高位。
  2026-10 的实况: 12 家基金公司发布 200+ 条纳指 ETF 溢价风险公告, 多只连续 5 个交易日
  溢价 >10%, 个别达 15%; 纳指科技 ETF 景顺一度 34.7%; 多家基金 10/8 开市起临停。
  对你而言: 溢价 10% 买入 = 纳指要先涨 10% 你才回本。所以本模块把溢价做成【硬闸门】,
  而不是一个可以被其它因子加权抵消掉的软分数。

【无未来函数】
  信号在 A股 T 日收盘评估, 用 T 日收盘价(实际是 T+1 开盘执行, 本文档口径为 T 收盘价,
  回测里用 shift(1) 保证"用昨天信号、今天执行")。因子面板通过 SERIES_LAG 保证美股侧
  不越界(见 nasdaq_factors 顶部说明)。
"""
from __future__ import annotations

from typing import List, Optional

import math
from decimal import Decimal

import numpy as np
import pandas as pd

from common import setup_logger

log = setup_logger("strategy.nasdaq_strategy")
_ACCOUNT_UNSET = object()


# ==================================================================== 标的筛选
def select_etfs(cfg: dict, premium_df: pd.DataFrame,
                price_df: Optional[pd.DataFrame] = None, asof: Optional[str] = None,
                holdings: Optional[List[dict]] = None, allowed_codes=None,
                **account_constraints) -> dict:
    """展示、买入可选、持仓管理三个独立集合；max_select 只限制展示。

    返回 {picks:[...], rejected:[...], all:[...], gate:{...}}
    """
    from collector.nasdaq_collector import load_pool
    pool = load_pool(cfg)
    max_n = int(pool.get("max_select", 3))
    block = float(pool.get("premium_block", 0.03))
    hard = float(pool.get("buy_hard_halt", pool.get("premium_hard", 0.20)))
    cheap = float(pool.get("premium_cheap", -0.005))
    cand = {it["code"]: it for it in pool.get("candidates", []) or []}

    if holdings is None:
        from live.nasdaq_positions import holdings as load_holdings
        holdings = load_holdings(cfg)
    held = {str(h["code"]).zfill(6): h for h in holdings if int(h.get("shares", 0)) > 0}
    rows = []
    if premium_df is not None and not premium_df.empty:
        available = premium_df.copy()
        if asof:
            available = available[pd.to_datetime(available["date"]) <= pd.Timestamp(asof).normalize()]
        today = pd.to_datetime(available["date"]).max()
        cur = available[pd.to_datetime(available["date"]) == today]
        for _, r in cur.iterrows():
            code = str(r["code"]).zfill(6)
            if code not in cand and code not in held:
                continue
            rows.append({
                "code": code, "name": r.get("name") or (cand.get(code) or held.get(code) or {}).get("name", code),
                "price": _f(r.get("price")), "nav": _f(r.get("nav")),
                "quote_at": r.get("quote_at") or str(r.get("date")),
                "nav_date": r.get("nav_date"), "nav_stale_days": _f(r.get("nav_stale_days")),
                "premium": _f(r.get("premium")), "premium_src": r.get("premium_src"),
            })
    # 补上没拿到溢价的候选(标注, 不参与排序)
    for code, it in {**cand, **held}.items():
        if not any(x["code"] == code for x in rows):
            rows.append({"code": code, "name": it.get("name", code), "price": None, "nav": None,
                         "nav_date": None, "nav_stale_days": None, "premium": None,
                         "premium_src": None})
    # z 只控制 L2 加仓；L1 保留数据、绝对熔断和账户资格。
    # z_gate_scope=all 仅保留给离线审计复现批次3，正式配置为 l2。
    from collector.nasdaq_collector import premium_regime, premium_percentile
    veto_z = float(pool.get("premium_veto_z", 2.5))
    for x in rows:
        rg = None
        if x["premium"] is not None:
            try:
                rg = premium_regime(cfg, x["code"], premium=x["premium"], asof=asof)
            except Exception as e:
                log.debug(f"溢价 regime 失败 {x['code']}: {e}")
        x["premium_regime"] = rg
        x["premium_anchor"] = (rg or {}).get("anchor")
        x["premium_sigma"] = (rg or {}).get("sigma")
        x["premium_z"] = (rg or {}).get("z")
        x["premium_regime_n"] = (rg or {}).get("n")
        # 全历史分位保留(回答"这在十几年里有多罕见"), 近期分位用于决策
        x["premium_pctile_recent"] = (rg or {}).get("pctile")
        try:
            x["premium_pct"] = (premium_percentile(cfg, x["code"], x["premium"])
                                if x["premium"] is not None else None)
        except Exception as e:
            log.debug(f"溢价分位失败 {x['code']}: {e}")
        z = x["premium_z"]
        hit_hard = x["premium"] is not None and x["premium"] > hard
        hit_z = z is not None and z >= veto_z
        x["lt2_allowed"] = lt2_allowed(cfg, x)
        if (cfg.get("nasdaq", {}).get("dca") or {}).get("z_gate_scope", "l2") != "all":
            x["blocked"] = bool(hit_hard)
            x["block_reason"] = f"绝对熔断: 溢价 {x['premium']:.1%} > {hard:.0%}" if hit_hard else ""
        elif rg is not None:
            x["blocked"] = bool(hit_hard or hit_z)
            x["block_reason"] = (
                f"绝对熔断: 溢价 {x['premium']:.1%} > {hard:.0%}" if hit_hard else
                (f"相对熔断: z={z:+.2f}σ ≥ {veto_z:.1f}σ(近{rg.get('n')}日常态 "
                 f"{rg.get('anchor', 0):.1%})" if hit_z else ""))
        else:
            # 拿不到 regime 历史 → 退回绝对阈值, 且必须让人看得见这是退路
            x["blocked"] = bool(hit_hard or (x["premium"] is not None and x["premium"] > block))
            x["block_reason"] = (f"退路口径(无 regime 历史): 溢价 > 绝对阈值 {block:.0%}"
                                 if x["blocked"] else "")
    rows.sort(key=lambda x: (x["premium"] is None, x["premium"] if x["premium"] is not None else 9))

    # 展示池沿用持仓与最低溢价候选的摘要；执行集合在下方独立筛全池。
    # 熔断候选仍展示；无溢价持仓仅参与卖出。
    valid = [x for x in rows if x["premium"] is not None]
    for x in rows:
        x["held"] = x["code"] in held
    if held:
        extra = next((x for x in valid if x["code"] in cand and x["code"] not in held), None)
        eligible = [x for x in valid if x["code"] in held or x is extra]
    else:
        eligible = valid
    picks = eligible[:max_n]
    pick_codes = {x["code"] for x in picks}
    decision = buy_selection(cfg, [x for x in rows if x["code"] in cand],
                             allowed_codes=allowed_codes, **account_constraints)
    buyable = decision["buyable"]
    selected = decision["selected"]
    # 最终买入标的必须可见，但展示截断永远不能改变决策。
    if selected and selected["code"] not in pick_codes:
        picks = ([selected] + picks)[:max_n]
        pick_codes = {x["code"] for x in picks}
    blocked = [x for x in rows if x["blocked"]]
    # rejected 只代表未展示；与全池执行资格、退出管理无关。
    rejected = [x for x in rows if x["code"] not in pick_codes]
    prem_vals = [x["premium"] for x in rows if x["premium"] is not None]
    lowest = min(prem_vals, default=None)
    # 溢价水位分级: 播报的颜色与措辞都依赖它, 所以由策略统一定义, 不交给渲染层猜。
    # 分级同时看两个世界: z 分数(相对近期常态)决定"贵不贵", 绝对溢价只用于熔断。
    zs = [x["premium_z"] for x in rows if x.get("premium_z") is not None]
    z_lo = min(zs) if zs else None
    anc = [x["premium_anchor"] for x in rows if x.get("premium_anchor") is not None]
    anc_lo = min(anc) if anc else None
    anc_s = f"近 60 日常态约 {anc_lo:.1%}" if anc_lo is not None else "无 regime 历史"
    if lowest is None:
        level, note = "未知", "溢价数据缺失"
    elif lowest > hard:
        level, note = "极高", f"全池最低溢价 {lowest:.1%} 已超绝对熔断线 {hard:.0%}"
    elif z_lo is not None and z_lo >= veto_z:
        level, note = "极高", (f"全池溢价都在自身常态 {veto_z:.1f}σ 之外(z 最低 {z_lo:+.2f}, {anc_s})")
    elif z_lo is not None and z_lo >= 0.8:
        level, note = "高", f"全池相对偏贵(z 最低 {z_lo:+.2f}, {anc_s}), 建议等小幅回落"
    elif z_lo is not None and z_lo <= -0.5:
        level, note = "低", f"存在相对便宜标的(z 最低 {z_lo:+.2f}, {anc_s}), 入场窗口"
    elif lowest <= cheap:
        level, note = "低", f"存在折价/平价标的(最低 {lowest:.1%}), 是较好的入场窗口"
    else:
        level, note = "中", f"溢价处于自身近期常态区间(z 最低 {z_lo if z_lo is None else round(z_lo, 2)}, {anc_s})"
    gate = {
        "block_threshold": block, "hard_threshold": hard, "cheap_threshold": cheap,
        "veto_z": veto_z,
        "any_buyable": len(buyable) > 0,
        "buyable_codes": [x["code"] for x in buyable],
        "base_buyable_codes": [x["code"] for x in buyable],
        "add_buyable_codes": [x["code"] for x in decision["add_buyable"]],
        "blocked_codes": [x["code"] for x in blocked],
        "lowest_premium": lowest,
        "premium_min": min(prem_vals, default=None),
        "premium_max": max(prem_vals, default=None),
        "premium_anchor": anc_lo, "premium_z_min": z_lo,
        "all_blocked": len(buyable) == 0,
        "level": level, "note": note,
        "halt_suspect": [x["code"] for x in picks if x["price"] is None],
    }
    if gate["all_blocked"] and decision.get("reason") in ("strategy_cap_reached", "strategy_market_value_unavailable"):
        gate["advice"] = "账户额度约束暂停新增买入：" + decision["reason"]
    elif gate["all_blocked"] and rows:
        # 只有【真的到了极端】才劝退。旧文案("等溢价回落到 p25=-0.5%")在 2026 年
        # 是空头支票: 从 10% 溢价回到平价历史上从未发生过, 照它执行等于永不建仓。
        if any(x.get("block_reason", "").startswith("绝对熔断") for x in rows):
            gate["advice"] = ("溢价已达绝对熔断线 → 今日【不建议场内买入】。这属于异常状态, "
                              "优先考虑 ①转场外 QDII 联接基金(无溢价, 但常有限购与申赎费) "
                              "②等溢价回落 ③买 A股宽基替代。")
        else:
            zs_r = f"z 最低 {z_lo:+.2f}" if z_lo is not None else "无 regime 数据"
            gate["advice"] = (f"买入可选池为空（数据/风险闸门/账户额度约束；{zs_r}） → 今日暂不买入。"
                              "注意: 这是【相对自身近期常态】的判断, 而非「溢价永远太高」。"
                              "若连续多日被拦, 说明溢价正在系统性上台阶, 需要重新审视窗口长度"
                              "而不是无限等待回落。")
    return {"picks": picks, "buyable": buyable, "rejected": rejected, "all": rows,
            "add_buyable": decision["add_buyable"], "gate": gate, "chosen": selected, "preference": decision, "asof": asof,
            "counts": {"pool": len(cand), "valid": sum(x["code"] in cand and
                       _f(x.get("premium")) is not None and (_f(x.get("price")) or 0) > 0 for x in rows),
                       "buyable": len(buyable), "base_buyable": len(buyable),
                       "add_buyable": len(decision["add_buyable"]), "display": len(picks), "holdings": len(held)}}


def buy_scope(cfg: dict) -> Optional[List[str]]:
    """买入作用域(用户授权范围), 来自 nasdaq.buy_only。缺省或空 → None(=全池)。

    只由【入口脚本】调用一次再向下传递, 纯规则函数(buy_selection)不自己读配置。
    理由: 作用域是【账户层的授权】, 不是策略规则。若让规则函数直接读生产配置,
    所有「池内该选谁」的单元测试都会被生产口径污染 —— 实测那样做会让 52 个用例全红,
    而它们并没有错, 只是被塞了一个不该由它们负责的前提。
    """
    raw = (cfg.get("nasdaq") or {}).get("buy_only") or []
    codes = [str(c).strip().zfill(6) for c in raw if str(c).strip()]
    return codes or None


def buy_selection(cfg: dict, rows: List[dict], *, expected_amount=None,
                  strategy_market_value_cny=0.0, submitted_pending_buy=0.0,
                  strategy_cap_cny=_ACCOUNT_UNSET, allowed_codes=None) -> dict:
    """唯一新增预算选择规则，日频/盘中同一输入产生同一结果。

    有限例外：底仓跨产品按绝对溢价排序，1pp 是该价差的选择容忍度；
    判断自身异常仍看近期 z，z 只拦 L2 加仓。
    只改变新增预算去向，不自动卖出旧持仓。多付金额按相同公平净值敞口估计，
    相对基准支付金额 × delta/(1+baseline premium)，不把 pp 当金额百分比。
    """
    from collector.nasdaq_collector import load_pool
    pool = load_pool(cfg)
    legacy = (cfg.get("nasdaq", {}).get("dca") or {}).get("z_gate_scope", "l2") == "all"
    hard = float(pool.get("buy_hard_halt", pool.get("premium_hard", .20)))
    cap = min(hard, float((cfg.get("nasdaq", {}).get("intraday") or {}).get("premium_cap", hard)))
    account = buy_allowance(cfg, strategy_market_value_cny=strategy_market_value_cny,
                            submitted_pending_buy=submitted_pending_buy,
                            strategy_cap_cny=((cfg.get("account") or {}).get("strategy_cap_cny")
                                              if strategy_cap_cny is _ACCOUNT_UNSET else strategy_cap_cny))
    candidates = {x["code"] for x in pool.get("candidates", [])}
    # 买入作用域(nasdaq.buy_only, 由【入口脚本】传入, 不在这里读配置):
    # 缩的是「能买谁」, 不缩「采集谁」—— 采集仍走全池, 否则持仓会被判缺价(F7)。
    # 缺省 None = 不生效; 测试直接调用本函数时因此保持原契约不变。
    if allowed_codes:
        candidates = candidates & {str(c).strip().zfill(6) for c in allowed_codes}
    eligible = [p for p in rows if p["code"] in candidates
                and _f(p.get("premium")) is not None and p["premium"] > -1
                and (_f(p.get("price")) or 0) > 0
                and p["premium"] <= cap
                and (not legacy or (not p.get("blocked") and lt2_allowed(cfg, p)))]
    if account["account_reason"] in ("strategy_cap_reached", "strategy_market_value_unavailable"):
        eligible = []
    # 有限例外：跨产品底仓选择按绝对溢价；自身贵贱判断仍由 regime z 完成。
    baseline = min(eligible, key=(lambda p: (p["premium"], _f(p.get("premium_z"))
                    if _f(p.get("premium_z")) is not None else float("inf")))
                   if legacy else (lambda p: p["premium"]), default=None)
    preferred = next((p for p in rows if p["code"] == "159941"), None)
    delta = preferred["premium"] - baseline["premium"] if baseline and preferred and _f(preferred.get("premium")) is not None else None
    if not preferred or not preferred.get("held"):
        reason = "no_holding"
    elif preferred not in eligible:
        reason = account["account_reason"] or "not_buyable"
    elif delta is None or Decimal(str(preferred["premium"])) - Decimal(str(baseline["premium"])) >= Decimal("0.01"):
        reason = "delta_ge_1pp"
    else:
        reason = ""
    triggered = reason == ""
    selected = preferred if triggered else baseline
    amount = float((cfg.get("nasdaq", {}).get("dca") or {}).get("daily_amount", 1000)
                   if expected_amount is None else expected_amount)
    if account["account_remaining_cny"] is not None:
        amount = min(amount, account["account_remaining_cny"])
    return {"baseline": baseline, "selected": selected, "preference_delta": delta,
            "expected_extra_amount": round(max(0., amount) * delta / (1 + baseline["premium"]), 2) if triggered else 0.,
            "triggered": triggered, "reason": reason, "buyable": eligible,
            "add_buyable": [p for p in eligible if lt2_allowed(cfg, p)],
            "expected_baseline_amount": max(0., amount),
            "expected_amount_basis": "daily_base_budget_clipped_by_account_allowance"}


def choose_etf(cfg: dict, picks: List[dict]) -> Optional[dict]:
    """兼容调用接口；所有选择均经唯一规则。"""
    # 旧调用方无行情价时仅查询排序；执行调用方必须提供完整有效行情。
    rows = [dict(p, price=p.get("price", 1.)) for p in picks]
    return buy_selection(cfg, rows)["selected"]


def _f(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


# ==================================================================== 策略① 每日定投
def lt2_allowed(cfg: dict, row: dict) -> bool:
    """L2 相对闸门；数据/绝对熔断/账户资格由底仓集合先保证。"""
    from collector.nasdaq_collector import load_pool
    z = _f(row.get("premium_z"))
    return z is None or z < float(load_pool(cfg).get("premium_veto_z", 2.5))


def premium_factor(prem: Optional[float], block: Optional[float] = None,
                   floor_: float = 0.5, cap: float = 1.2,
                   anchor: Optional[float] = None, sigma: Optional[float] = None,
                   slope: float = 0.4, veto_z: float = 2.5) -> float:
    """唯一溢价倍率：clip(1 − 0.4z, floor_, 1.2)。

    无 regime 时沿用绝对阈值退路的形状，同样受下限保护。
    z 只否决 L2，不再把 L1 倍率清零；绝对熔断由资格闸门执行。
    """
    if not 0 <= float(floor_) <= cap:
        raise ValueError("premium_factor_floor 必须位于 [0, cap]")
    if prem is None:
        return max(float(floor_), 0.5)
    prem = float(prem)
    if anchor is not None and sigma is not None:
        sd = float(sigma)
        if np.isfinite(sd) and sd > 1e-9:
            z = (prem - float(anchor)) / sd
            return float(np.clip(1.0 - float(slope) * z, floor_, cap))
    b = 0.03 if block is None else float(block)
    if prem > b:
        return float(floor_)
    if prem <= 0:
        return cap
    return float(np.clip(1.0 - prem / b * 0.8, max(0.2, floor_), 1.0))


def dca_multiplier(cfg: dict, snapshot: dict, premium: Optional[float] = None,
                   oversold_boost: Optional[float] = None,
                   oversold_depth: Optional[float] = None,
                   premium_factor_override: Optional[float] = None,
                   regime: Optional[dict] = None) -> dict:
    """定投倍率的【单一真相来源】(日频定投与盘中指令都调它, 避免两套公式漂移)。

      base           = clamp(0.5 + 0.5×score_dca, 0, 1) × 2      ∈ [0, 2]
      oversold_boost = 1 + 0.5 × 回撤深度(相对近一年高点, 上限 20%)  ∈ [1, 1.5]
      premium_factor = 见 premium_factor()
      mult           = clamp(base × oversold_boost × premium_factor, mult_min, mult_max)

    L1 传当前溢价，保底系数不替代数据/绝对熔断/账户闸门。
    L2 的 z 资格由 lt2_allowed 判定；定价仍由原 regime/gap_cap 逻辑负责。
    """
    ns = cfg.get("nasdaq", {})
    dc = ns.get("dca", {}) or {}
    from collector.nasdaq_collector import load_pool
    block = float(load_pool(cfg).get("premium_block", 0.03))
    mult_min = float(dc.get("mult_min", 0.0))
    mult_max = float(dc.get("mult_max", 2.0))

    # 未知因子不能解释成中性；执行闸门先于倍率下限，避免 mult_min 复活预算。
    s = _f(snapshot.get("score_dca"))
    paused_reason = None
    if not dc.get("enabled", True):
        paused_reason, note = "dca_disabled", "定投已关闭 → 不生成可执行买入数量"
    elif snapshot.get("ok") is False or s is None or not np.isfinite(s):
        paused_reason, note = "factor_unavailable", "因子快照不可用或定投分数缺失/非有限 → 仅保留参考价格"
    if paused_reason:
        return {"score_dca": None, "base": 0.0, "oversold_depth": 0.0,
                "oversold_boost": 1.0, "premium": premium, "premium_factor": 0.0,
                "premium_anchor": None, "premium_sigma": None, "premium_z": None,
                "mult": 0.0, "mult_min": mult_min, "mult_max": mult_max,
                "paused_reason": paused_reason, "note": note}
    base = float(np.clip(0.5 + 0.5 * s, 0.0, 1.0)) * 2.0
    if oversold_boost is None or oversold_depth is None:
        # 只读一次 NDX 序列, 然后把算结果回传, 供同批次的其他标的复用
        od, dd = _oversold_depth(cfg, asof=snapshot.get("asof")) if snapshot.get("asof") else _oversold_depth(cfg)
        oversold_boost = 1.0 + 0.5 * od if oversold_boost is None else oversold_boost
        oversold_depth = dd if oversold_depth is None else oversold_depth
    # 优先用 regime 相对口径(nasdaq_collector.premium_regime 的产物)
    rg = regime if isinstance(regime, dict) else {}
    anchor, sigma = rg.get("anchor"), rg.get("sigma")
    z = rg.get("z")
    pf = (float(premium_factor_override) if premium_factor_override is not None
          else premium_factor(premium, block, anchor=anchor, sigma=sigma,
                              floor_=float(dc.get("premium_factor_floor", 0.5))))
    mult = float(np.clip(base * float(oversold_boost) * pf, mult_min, mult_max))
    if premium_factor_override is not None:
        note = f"溢价系数由调用方指定为 {pf:.2f}(盘中挂单口径, 见 nasdaq_intraday)"
    elif premium is None:
        note = "溢价未知, 按半仓保守处理"
    elif anchor is not None and sigma is not None and z is not None:
        state = "相对便宜" if z < -0.3 else ("常态" if z < 0.8 else "相对偏贵")
        note = (f"溢价 {premium:.1%} vs 近{rg.get('n', '?')}日常态 {float(anchor):.1%}"
                f"(z={z:+.2f}, {state}) → 系数 {pf:.2f}")
        if pf <= 0:
            note = (f"溢价 {premium:.1%} 已超近{rg.get('n', '?')}日常态 "
                    f"{float(anchor):.1%} 的 2.5σ(z={z:+.2f}) → 极端, 熔断停投")
    elif premium > block:
        note = f"溢价 {premium:.1%} > 退路阈值 {block:.1%}，系数 {pf:.2f}(无 regime 数据)"
    elif premium <= 0:
        note = f"折价 {premium:.1%}, 打折买入"
    else:
        note = f"溢价 {premium:.1%}, 倍率折减至 {pf:.2f}"
    return {"score_dca": round(s, 3), "base": round(base, 3),
            "oversold_depth": round(float(oversold_depth), 4),
            "oversold_boost": round(float(oversold_boost), 3),
            "premium": premium, "premium_factor": round(pf, 3),
            "premium_anchor": None if anchor is None else round(float(anchor), 5),
            "premium_sigma": None if sigma is None else round(float(sigma), 5),
            "premium_z": z,
            "mult": round(mult, 3), "mult_min": mult_min, "mult_max": mult_max,
            "note": note}


def product_cap_cny(cfg, code):
    """单产品额度查询接口；本批次配置为空，不宣称已建立产品集中度控制。"""
    return ((cfg.get("account") or {}).get("product_caps_cny") or {}).get(str(code).zfill(6))


def buy_allowance(cfg, *, strategy_market_value_cny=0.0, submitted_pending_buy=0.0,
                  strategy_cap_cny=_ACCOUNT_UNSET):
    """账户市值硬额度的唯一口径；None 表示显式未配置。"""
    cap = ((cfg.get("account") or {}).get("strategy_cap_cny")
           if strategy_cap_cny is _ACCOUNT_UNSET else strategy_cap_cny)
    pending = float(submitted_pending_buy)
    if not np.isfinite(pending) or pending < 0:
        raise ValueError("未决买入占用必须非负有限")
    if cap is not None and (not np.isfinite(float(cap)) or float(cap) < 0):
        raise ValueError("strategy_cap_cny 必须非负有限或留空")
    if strategy_market_value_cny is None:
        return {"strategy_cap_cny": cap, "strategy_market_value_cny": None,
                "submitted_pending_buy": pending, "account_remaining_cny": 0.0,
                "account_reason": "strategy_market_value_unavailable"}
    mv = float(strategy_market_value_cny)
    if not np.isfinite(mv) or mv < 0:
        raise ValueError("策略市值必须非负有限")
    remaining = max(0.0, float(cap) - mv - pending) if cap is not None else None
    return {"strategy_cap_cny": cap, "strategy_market_value_cny": mv,
            "submitted_pending_buy": pending, "account_remaining_cny": remaining,
            "account_reason": "strategy_cap_unconfigured" if cap is None else
                              ("strategy_cap_reached" if remaining <= 0 else "")}


def dca_plan(cfg: dict, snapshot: dict, selection: dict, *, spent_today=0.0,
             submitted_pending_buy=0.0, strategy_market_value_cny=0.0,
             strategy_cap_cny=_ACCOUNT_UNSET) -> dict:
    """候选池每天择一，全部 daily_amount × dca_multiplier 预算给选中标的。"""
    ns = cfg.get("nasdaq", {})
    dc = ns.get("dca", {}) or {}
    if not dc.get("enabled", True):
        return {"enabled": False, "reason": "定投关闭(config.nasdaq.dca.enabled=false)"}
    account = buy_allowance(cfg, strategy_market_value_cny=strategy_market_value_cny,
                            submitted_pending_buy=submitted_pending_buy, strategy_cap_cny=strategy_cap_cny)
    amount = float(dc.get("daily_amount", 1000))
    score_dca = _f(snapshot.get("score_dca"))
    score_dca = 0.0 if score_dca is None else score_dca
    base = float(np.clip(0.5 + 0.5 * score_dca, 0.0, 1.0)) * 2.0

    oversold, dd = _oversold_depth(cfg, asof=snapshot.get("asof")) if snapshot.get("asof") else _oversold_depth(cfg)
    oversold_boost = 1.0 + 0.5 * oversold

    picks = selection.get("picks", [])
    gate = selection.get("gate", {})
    per = {}
    total = 0.0
    admitted = 0.0
    account_limited = False
    preference = buy_selection(cfg, selection.get("all", picks),
                               strategy_market_value_cny=strategy_market_value_cny,
                               submitted_pending_buy=submitted_pending_buy,
                               strategy_cap_cny=account["strategy_cap_cny"])
    chosen = preference["selected"]
    if chosen:
        p = chosen
        # 日频口径: 传【当前】溢价 + 它的 regime —— 两者一起决定"今天到底买不买/买多少"
        m = dca_multiplier(cfg, snapshot, premium=p.get("premium"),
                           oversold_boost=oversold_boost, oversold_depth=dd,
                           regime=p.get("premium_regime"))
        mult = m["mult"]
        admitted = round(amount * mult, 2)
        amt = max(0.0, admitted - spent_today - submitted_pending_buy)
        remaining = account["account_remaining_cny"]
        if remaining is not None:
            account_limited = amt > remaining
            amt = min(amt, remaining)
        amt = math.floor(round(amt * 100, 8)) / 100
        per[p["code"]] = {"name": p["name"], "premium": p.get("premium"),
                          "mult": round(mult, 3), "amount": amt,
                          "premium_factor": m["premium_factor"],
                          "premium_anchor": m.get("premium_anchor"),
                          "premium_z": m.get("premium_z"),
                          "note": m["note"]}
        total += amt
    if not per and gate.get("all_blocked"):
        reason = "全池高溢价, 今日定投暂停(不建议在溢价位买入)"
    elif not per:
        reason = "无可用标的(溢价数据缺失), 今日定投暂停"
    elif total <= 0:
        reason = next(iter(per.values()))["note"]
    else:
        reason = ""
    if account["account_reason"] in ("strategy_cap_reached", "strategy_market_value_unavailable"):
        reason = account["account_reason"]
    elif account_limited and total <= 0:
        reason = "strategy_cap_reached"
    elif total <= 0 and per and (spent_today or submitted_pending_buy):
        reason = "budget_used"
    return {
        **account, "spent_today": spent_today, "filled_gross_buy": spent_today,
        "admitted_budget": admitted, "account_limited": account_limited,
        "budget_overcommitted": spent_today + submitted_pending_buy > admitted,
        "product_cap_cny": product_cap_cny(cfg, chosen["code"]) if chosen else None,
        "enabled": True, "daily_amount_base": amount,
        "score_dca": round(score_dca, 3), "mult_base": round(base, 3),
        "oversold_depth": round(dd, 4), "oversold_boost": round(oversold_boost, 3),
        "picks": picks, "chosen": chosen, "preference": preference,
        "counts": dict(selection.get("counts", {}), buyable=len(preference["buyable"]),
                       base_buyable=len(preference["buyable"]), add_buyable=len(preference["add_buyable"])),
        "per_etf": per, "total_amount": round(total, 2),
        "paused": len(per) == 0 or total <= 0, "reason": reason,
    }


def _oversold_depth(cfg: dict, lookback: int = 250, asof: Optional[str] = None) -> tuple:
    """纳指相对近 lookback 日高点的回撤深度 ∈ [0,1] 与原始回撤(负数)。"""
    from collector.nasdaq_collector import load_series
    ndx = load_series(cfg, "NDX")
    if ndx is None or ndx.empty:
        return 0.0, 0.0
    if asof:
        from collector.nasdaq_collector import asof_align
        dates = pd.Series(pd.to_datetime(ndx["date"]).values, index=pd.to_datetime(ndx["date"]))
        cutoff = asof_align([pd.Timestamp(asof).normalize()], dates, lag=1).iloc[0]
        ndx = ndx[pd.to_datetime(ndx["date"]) <= cutoff]
    c = ndx["close"].astype(float)
    if len(c) < 30:
        return 0.0, 0.0
    hi = c.rolling(min(lookback, len(c))).max().iloc[-1]
    dd = float(c.iloc[-1] / hi - 1.0) if hi > 0 else 0.0
    depth = float(np.clip(-dd / 0.20, 0.0, 1.0))     # 回撤 20% 记满分
    return depth, dd


# ==================================================================== 策略② 趋势交易
def _add_trend_indicators(d: pd.DataFrame, ns: dict) -> None:
    """日频信号与回测使用相同的均线、ATR、突破价和效率比。"""
    from strategy.entry_exit import atr, efficiency_ratio

    d["ma"] = d["close"].rolling(int(ns.get("ma_gate", 60))).mean()
    d["atr"] = atr(d, int(ns.get("atr_period", 14)))
    d["dc_prev"] = d["high"].shift(1).rolling(int(ns.get("donchian", 20))).max()
    d["er"] = efficiency_ratio(d["close"], int(ns.get("er_n", 30)))


def trend_frame(cfg: dict, code: str, asof: Optional[str] = None) -> pd.DataFrame:
    """为某只 ETF 构造趋势指标(用 ETF 自身日线, 因为它才是可交易的东西)。

    指标与全项目 ETF 趋势系统(entry_exit)同源: MA 闸门 + Donchian 突破 + ER 趋势质量 + ATR 移动止损。
    """
    from collector.nasdaq_collector import load_etf_daily
    ns = cfg.get("nasdaq", {}).get("trend", {}) or {}
    d = load_etf_daily(cfg, code)
    if d is None or d.empty:
        return pd.DataFrame()
    if asof:
        d = d[pd.to_datetime(d["date"]) <= pd.Timestamp(asof).normalize()]
    d = d.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    _add_trend_indicators(d, ns)
    d["vol_ma"] = d["volume"].rolling(20).mean() if "volume" in d.columns else np.nan
    d["trend_up"] = d["close"] > d["ma"]
    d["breakout"] = d["close"] > d["dc_prev"]
    vm = ns.get("vol_mult_entry", None)
    d["vol_ok"] = True if vm is None else (d["volume"] > float(vm) * d["vol_ma"])
    return d


def trend_signal(cfg: dict, code: str, snapshot: dict, premium: Optional[float],
                 market_data_missing: bool = False,
                 regime: Optional[dict] = None) -> dict:
    """单只 ETF 的趋势状态与操作建议。

    返回两套并列口径(勿混):
      state  : 策略自身趋势影子状态 —— "在场"/"空仓"(按信号序列推演)
      action : 给持仓人的操作建议 —— "进场/持有/观望/减仓/空仓等待"
    两者可以不同, 例如 state=在场(趋势未破)但 action=减仓(溢价极端)。
    """
    ns = cfg.get("nasdaq", {}).get("trend", {}) or {}
    er_min = float(ns.get("er_min", 0.30))
    atr_mult = float(ns.get("atr_trail_mult", 4.0))
    veto = float(ns.get("factor_veto", 0.6))
    from collector.nasdaq_collector import load_pool

    d = trend_frame(cfg, code, asof=snapshot.get("asof"))
    if d.empty or len(d) < 70:
        return {"code": code, "action": "无数据", "reason": "ETF 日线不足(先采集)"}

    last = d.iloc[-1]
    prev_entries = d["trend_up"] & d["breakout"] & (d["er"] > er_min) & d["vol_ok"]
    entry_sig = bool(prev_entries.iloc[-1]) if len(prev_entries) else False
    score = snapshot.get("score")
    score = 0.0 if score is None else float(score)

    # 溢价硬闸门: 与定投同源 —— 决策量是 z 分数(相对自身近 60 日常态),
    # 绝对阈值只在拿不到 regime 时兜底。
    pool = load_pool(cfg)
    block = float(pool.get("premium_block", 0.03))
    hard = float(pool.get("buy_hard_halt", pool.get("premium_hard", 0.20)))
    veto_z = float(pool.get("premium_veto_z", 2.5))
    rg = regime if isinstance(regime, dict) else None
    z = (rg or {}).get("z")
    z_hit = z is not None and z >= veto_z
    hard_hit = premium is not None and premium > hard
    blocks = []
    if premium is None:
        blocks.append("溢价数据缺失(保守: 不建议新进)")
    elif rg is not None:
        if hard_hit:
            blocks.append(f"溢价 {premium:.1%} > 绝对熔断线 {hard:.0%}(异常, 不建议新进)")
        elif z_hit:
            blocks.append(f"溢价 {premium:.1%} 高于近{rg.get('n')}日常态 "
                          f"{rg.get('anchor', 0):.1%} 达 {z:+.2f}σ(相对偏贵, 不建议新进)")
    elif premium > block:
        blocks.append(f"溢价 {premium:.1%} > {block:.0%}(无 regime 历史, 退回绝对阈值, 不建议新进)")
    if score < -veto:
        blocks.append(f"因子分 {score:+.2f} < -{veto:.2f}(强空头, 否决做多)")
    if market_data_missing:
        blocks.append("行情数据缺失")

    # 持仓/止损状态(用最后一段 Donchian+ATR 模拟持仓期最高收盘)
    holding, trail, _ = _simulate_state(d, er_min, atr_mult)

    # 【口径区分 —— 这里曾出过一个会误导人的 bug】
    # state  = 策略自身的【趋势影子状态】(按信号序列推演, 与"你到底买没买"无关)
    # action = 给持仓人的【操作建议】, 必须与 blockers 自洽
    # 旧实现只要 holding 就把 action 覆盖成"持有", 结果一只溢价 8.8%、闸门明确拦截的
    # ETF 会被播报成"持有" —— 用户看到的是"持有", 却看不到"现在别进"。故拆开。
    if holding:
        state = "在场"
        policy = pool.get("premium_exit_policy", {}) or {}
        threshold = policy.get("threshold")
        if policy.get("enabled", False) and threshold is None:
            raise ValueError("启用 premium_exit_policy 必须显式配置 threshold")
        if policy.get("enabled", False) and premium is not None and premium >= float(threshold):
            action = "减仓"
            blocks.append("溢价收缩风险：已启用独立卖出政策")
        else:
            action = "持有"
    else:
        state = "空仓"
        if entry_sig and not blocks:
            action = "进场"
        elif entry_sig:
            action = "观望"          # 进场信号已触发, 但被闸门拦下(见 blockers)
        else:
            action = "空仓等待"

    return {
        "code": code, "action": action, "state": state,
        "action_hint": ("若你当前无仓位, 请按「观望/进场」理解; 「持有」仅指策略趋势仍在场"
                        if state == "在场" else "当前建议建仓" if action == "进场" else "无需操作"),
        "close": _f(last["close"]),
        "ma": _f(last["ma"]), "er": _f(last["er"]),
        "entry_sig": entry_sig, "holding": holding,
        "trail_stop": trail, "premium": premium,
        "score": score, "blockers": blocks,
        "as_of": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
    }


def _simulate_state(d: pd.DataFrame, er_min: float, atr_mult: float) -> tuple:
    """跑一遍信号序列得到"今天是否在场 + 移动止损位"。

    进场:trend_up & breakout & ER>er_min (& vol_ok)
    离场:最低价触及 (持仓期最高收盘 - atr_mult×ATR)
    下一根开盘执行 —— 与回测完全同一套规则, 实盘与回测不会各说各话。
    """
    entry = (d["trend_up"] & d["breakout"] & (d["er"] > er_min) & d["vol_ok"]).values
    opens = d["open"].values if "open" in d.columns else d["close"].values
    lows = d["low"].values if "low" in d.columns else d["close"].values
    closes = d["close"].values
    atrs = d["atr"].values
    pos = None
    for i in range(1, len(d)):
        sig = i - 1
        if pos is None:
            if entry[sig] and np.isfinite(opens[i]) and opens[i] > 0:
                pos = {"entry_px": opens[i], "hh": opens[i]}
        else:
            pos["hh"] = max(pos["hh"], closes[i - 1])
            a = atrs[sig] if np.isfinite(atrs[sig]) else pos["entry_px"] * 0.02
            stop = pos["hh"] - atr_mult * a
            if lows[i] <= stop:
                pos = None
    if pos is None:
        return False, None, None
    a = atrs[-1] if np.isfinite(atrs[-1]) else pos["entry_px"] * 0.02
    return True, float(pos["hh"] - atr_mult * a), float(pos["hh"])


# ==================================================================== 回测
def backtest_trend_nav(cfg: dict, series_df: pd.DataFrame, label: str = "") -> dict:
    """趋势策略 walk-forward 回测(可跑在指数或 ETF 上)。

    规则与 trend_signal / _simulate_state 完全一致 → 回测即实盘, 不存在两套逻辑。
    无未来: 信号 bar i-1 评估, bar i 开盘执行; 净值按前一日仓位吃当日收益。
    """
    ns = cfg.get("nasdaq", {}).get("trend", {}) or {}
    er_min = float(ns.get("er_min", 0.30))
    atr_mult = float(ns.get("atr_trail_mult", 4.0))
    cost = 0.0005
    vol_mult = ns.get("vol_mult_entry", None)

    d = series_df.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    for field in ("open", "high", "low"):
        if field not in d.columns:
            d[field] = d["close"]
    _add_trend_indicators(d, ns)
    entry = ((d["close"] > d["ma"]) & (d["close"] > d["dc_prev"]) & (d["er"] > er_min)).values
    if vol_mult is not None and "volume" in d.columns:
        vol_ma = d["volume"].rolling(20).mean()
        entry = entry & np.asarray(d["volume"] > float(vol_mult) * vol_ma)

    opens, lows, closes = d["open"].values, d["low"].values, d["close"].values
    atrs, dates = d["atr"].values, d["date"].values
    trades, pos = [], None
    in_mkt = np.zeros(len(d), dtype=bool)
    for i in range(1, len(d)):
        sig = i - 1
        if pos is None:
            if entry[sig] and np.isfinite(opens[i]) and opens[i] > 0:
                pos = {"i": i, "px": opens[i], "date": dates[i], "hh": opens[i]}
        else:
            in_mkt[i] = True
            pos["hh"] = max(pos["hh"], closes[i - 1])
            a = atrs[sig] if np.isfinite(atrs[sig]) else pos["px"] * 0.02
            trail = pos["hh"] - atr_mult * a
            if lows[i] <= trail:
                trades.append({"entry": pos["date"], "exit": dates[i],
                               "ret": (trail - pos["px"]) / pos["px"] - cost,
                               "bars": i - pos["i"], "reason": "trail"})
                pos = None
    if pos is not None:
        trades.append({"entry": pos["date"], "exit": dates[-1],
                       "ret": (closes[-1] - pos["px"]) / pos["px"] - cost,
                       "bars": len(d) - pos["i"], "reason": "eod"})
    ret = d["close"].pct_change().fillna(0.0)
    flag = pd.Series(in_mkt, index=d["date"]).shift(1, fill_value=False)
    nav = (1 + ret * flag.values).cumprod()
    bh = (1 + ret).cumprod()
    return {"label": label, "nav": nav, "bh": bh, "trades": pd.DataFrame(trades),
            "in_mkt": flag, "dates": d["date"], "entry": pd.Series(entry, index=d["date"])}


def perf(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 2:
        return {"total": np.nan, "cagr": np.nan, "max_dd": np.nan, "sharpe": np.nan}
    total = float(nav.iloc[-1] - 1)
    dd = float((nav / nav.cummax() - 1).min())
    r = nav.pct_change().dropna()
    years = len(nav) / 252
    cagr = float(nav.iloc[-1] ** (1 / years) - 1) if years > 0 and nav.iloc[-1] > 0 else np.nan
    sharpe = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    return {"total": total, "cagr": cagr, "max_dd": dd, "sharpe": sharpe}


# ==================================================================== 总控
def run(cfg: dict, snapshot: Optional[dict] = None, allowed_codes=None) -> dict:
    """产出一份完整决策(定投 + 趋势), 供简报与复盘消费。"""
    from collector.nasdaq_collector import load_premium
    from strategy.nasdaq_factors import latest_snapshot
    from live import nasdaq_positions as posmod
    ledger_state = posmod.load(cfg)
    confirmed_holdings = posmod.holdings(cfg, ledger_state)
    snap = snapshot or latest_snapshot(cfg, strict=False)
    pm = load_premium(cfg, days=10)
    if not pm.empty:
        if snap.get("asof"):
            pm = pm[pd.to_datetime(pm["date"]) <= pd.Timestamp(snap["asof"]).normalize()]
        pm = pm[pd.to_datetime(pm["date"]) == pd.to_datetime(pm["date"]).max()]
    constraints = posmod.account_constraints(cfg, ledger_state, pm.to_dict("records"))
    selection = select_etfs(cfg, pm, holdings=confirmed_holdings, asof=snap.get("asof"),
                            allowed_codes=allowed_codes, **constraints)
    prem_of = {x["code"]: x["premium"] for x in selection["all"]}
    name_of = {x["code"]: x["name"] for x in selection["all"]}
    regime_of = {x["code"]: x.get("premium_regime") for x in selection["all"]}

    trend = []
    for p in selection["picks"]:
        st = trend_signal(cfg, p["code"], snap, prem_of.get(p["code"]),
                          regime=regime_of.get(p["code"]))
        st["name"] = name_of.get(p["code"], p["code"])
        st["in_tracking"] = True
        trend.append(st)

    from live import nasdaq_positions as posmod
    from strategy.nasdaq_intraday import build_sells, build_buys
    day = snap.get("asof")
    frame = pd.DataFrame(selection["all"])
    for r in selection["all"]:
        r["fair"] = r["price"] / (1 + r["premium"]) if r["price"] and r["premium"] is not None else None
    tod = posmod.today_orders(cfg, date=day, st=ledger_state)
    spent = sum(float(o.get("buy_amount", 0)) for o in tod.values())
    constraints = posmod.account_constraints(cfg, ledger_state, selection["all"])
    dca = dca_plan(cfg, snap, selection, spent_today=spent, **constraints)
    buys = build_buys(cfg, {"asof": day}, selection, snap, spent_today=spent, **constraints)
    st = posmod.refresh_peak(cfg, st=ledger_state, asof=day, save_it=False)
    sells = build_sells(cfg, frame, posmod.holdings(cfg, st), buys=buys, asof=day)
    return {
        "asof": snap.get("asof"), "snapshot": snap, "selection": selection,
        "dca": dca, "trend": trend, "sells": sells, "buys": buys,
        "premium_table": selection["all"],
        "ledger_status": posmod.ledger_status(cfg, ledger_state),
        "investment_display": posmod.investment_display(ledger_state, constraints["strategy_market_value_cny"]),
    }
