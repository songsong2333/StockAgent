"""买入作用域(nasdaq.buy_only)测试 —— 用户 2026-10-20 拍板「只定投 513110」。

作用域是【账户层授权】, 不是策略规则: 它只缩「能买谁」, 不缩「采集谁」。
所以这里守三条不变量:
  1. 有作用域时, 无论如何都不得选中作用域外的标的(哪怕它更便宜);
  2. 作用域内没有可用报价时, 结果是【0 股 + 明确原因】, 不许静默回退到全池;
  3. 作用域不影响采集范围 —— 否则持仓一旦不在白名单就会缺价, 进而触发
     strategy_market_value_unavailable 把当日额度整体归零(F7)。
"""
from __future__ import annotations


from common import load_config


def _row(code, prem, fair=2.0, anchor=0.10, sigma=0.02):
    """构造一行选池结果; 价格与溢价自洽, 便于手算。"""
    z = (prem - anchor) / sigma
    return {"code": code, "name": f"ETF{code}", "price": round(fair * (1 + prem), 4),
            "fair": fair, "premium": prem, "premium_pctile": 0.5, "premium_pctile_all": 0.5,
            "premium_anchor": anchor, "premium_sigma": sigma, "premium_z": z,
            "premium_regime_n": 60, "nav_date": "2026-09-30", "nav_stale_days": 9}


def test_buy_scope_parsing():
    """缺省/空 = None(全池); 有值则规范化成 6 位代码。"""
    from strategy.nasdaq_strategy import buy_scope
    cfg = load_config()
    cfg = {**cfg, "nasdaq": {**cfg["nasdaq"], "buy_only": []}}
    assert buy_scope(cfg) is None
    cfg["nasdaq"]["buy_only"] = [" 513110 "]
    assert buy_scope(cfg) == ["513110"]


def test_scope_never_buys_outside_even_if_cheaper():
    """159941 溢价更低, 但作用域只允许 513110 → 必须选 513110。"""
    from strategy.nasdaq_strategy import buy_selection
    cfg = load_config()
    rows = [_row("159941", .05), _row("513110", .12)]
    free = buy_selection(cfg, rows)
    assert free["selected"]["code"] == "159941"          # 无作用域时按溢价最低
    scoped = buy_selection(cfg, rows, allowed_codes=["513110"])
    assert scoped["selected"]["code"] == "513110"
    assert {p["code"] for p in scoped["buyable"]} == {"513110"}


def test_scope_with_no_quote_returns_empty_not_fallback():
    """作用域内标的当日无报价 → 不得回退去买作用域外的标的。"""
    from strategy.nasdaq_strategy import buy_selection
    cfg = load_config()
    res = buy_selection(cfg, [_row("159941", .05)], allowed_codes=["513110"])
    assert res["selected"] is None and res["buyable"] == []


def test_build_buys_reports_scope_unavailable():
    """0 股的原因必须是 buy_scope_unavailable, 不能误报成溢价闸门。"""
    from strategy.nasdaq_intraday import build_buys
    cfg = load_config()
    sel = {"picks": [_row("159941", .05)], "all": [_row("159941", .05)],
           "buyable": [], "rejected": [], "gate": {}}
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, sel, {"score_dca": 0.0},
                     spent_today=0.0, allowed_codes=["513110"])
    assert res["orders"] == []
    assert res["paused_reason"] == "buy_scope_unavailable"
    # 参考价也不能借作用域外的标的展示
    assert res["chosen"] is None


def test_scope_does_not_shrink_collection():
    """作用域只改决策, 不改采集 —— pool_codes 必须与 buy_only 无关。"""
    import collector.nasdaq_collector as nc
    cfg = load_config()
    before = nc.pool_codes(cfg)
    cfg = {**cfg, "nasdaq": {**cfg["nasdaq"], "buy_only": ["513110"]}}
    assert nc.pool_codes(cfg) == before
    assert "513110" in before and len(before) > 1


def test_real_mandate_codes_are_in_pool():
    """生产作用域必须是候选池的真子集(否则当日永远买不进, 且原因会被误报)。"""
    from collector.nasdaq_collector import load_pool
    from strategy.nasdaq_strategy import buy_scope
    cfg = load_config()
    scope = buy_scope(cfg)
    if scope:                                  # 允许用户以后清空该配置
        pool = {x["code"] for x in load_pool(cfg).get("candidates", [])}
        assert set(scope) <= pool, f"作用域 {scope} 不在候选池 {sorted(pool)} 内"
