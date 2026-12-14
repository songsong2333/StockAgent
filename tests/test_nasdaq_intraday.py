"""纳指【盘中指令】测试 —— 覆盖实时解析 / 定价口径 / 股数边界 / 卖出自洽 / 盘后审计。

与 tests/test_nasdaq.py(日频)分开的理由: 这一层面对的是【可下单的数字】(挂单价、股数、
卖出档), 出错的代价比"日频建议"更直接 —— 少写一个 0 就是十倍仓位, 卖出档加起来超过持仓
就会发出无法执行的指令。所以这里的断言刻意写成"算术恒等式"而不是"看起来对":
  · 目标买入价 == 公平净值 × (1 + 溢价预算 + 期指微调)    —— 逐项可复算
  · 股数 ∈ [share_min, share_max] 且为 100 的整数倍
  · 卖出各档股数之和 == 持仓股数                          —— 恒等式, 不是近似
  · 溢价极值时必须仍保留保护性止损(曾因档位分配写错而把止损整档吃掉)
"""
from __future__ import annotations

import pandas as pd
import pytest

from common import load_config


@pytest.fixture(scope="module")
def cfg():
    from copy import deepcopy
    c = deepcopy(load_config())
    # 本文件的股数断言全部按「日预算 4000 元、share 600~3000」标定。
    # 生产 daily_amount 会随建仓期变（2026-10-22 起 15000，见 docs/nasdaq_direction_2026-10-21.md），
    # 不能当作测试前提 —— 否则一次调参就会让"L2 加仓档是否还有空间"这类不变量
    # 因为 base 先顶满 share_max 而静默失效（#18 口径混层 + #6 式静默死亡）。
    c['nasdaq']['dca']['daily_amount'] = 4000
    c['nasdaq']['intraday'].update(share_min=600, share_max=3000)
    return c


# ==================================================================== 实时解析
def test_etf_line_fields():
    """A股 ETF 新浪 hq 字段口径(名称,今开,昨收,现价,最高,最低,买一,卖一,量,额)。"""
    line = ('var hq_str_sh513100="纳指ETF国泰,2.374,2.374,2.393,2.394,2.370,2.392,2.393,'
            '114496431,272439951.000,' + "0,0," * 10 + '2026-10-09,13:38:18,00,";')
    from collector.nasdaq_realtime import parse_etf_line
    r = parse_etf_line(line)
    assert r["code"] == "513100"
    assert r["price"] == 2.393
    assert r["prev_close"] == 2.374
    assert r["bid"] == 2.392 and r["ask"] == 2.393
    assert r["amount"] == 272439951.0
    assert r["pct"] == pytest.approx(2.393 / 2.374 - 1, abs=1e-6)   # pct 保留 6 位
    # 量×价 ≈ 额(交叉校验字段没错位)
    assert abs(r["volume"] * 2.380 - r["amount"]) / r["amount"] < 0.05


def test_etf_line_halted_or_preopen_is_none():
    """停牌/未开盘现价为 0 → 必须返回 None, 不许把 0 当价格去算溢价。"""
    from collector.nasdaq_realtime import parse_etf_line
    line = 'var hq_str_sh513100="纳指ETF国泰,0.000,2.374,0.000,0.000,0.000,0,0,0,0.000";'
    assert parse_etf_line(line) is None


def test_futures_line_fields_and_high_low_guard():
    """外盘期指 15 字段; 高低价若与现价矛盾(字段顺序漂移)必须置 None 而不是照用。"""
    from collector.nasdaq_realtime import parse_futures_line
    ok = ('var hq_str_hf_NQ="31163.475,,31162.000,31163.000,31165.500,30953.000,13:38:18,'
          '30969.500,31020.500,0,2,3,2026-10-09,纳斯达克指数期货,0";')
    r = parse_futures_line(ok)
    assert r["sym"] == "NQ" and r["price"] == 31163.475
    assert r["prev_close"] == 30969.5 and r["high"] == 31165.5 and r["low"] == 30953.0
    assert r["pct"] == pytest.approx(31163.475 / 30969.5 - 1, abs=1e-6)

    bad = ('var hq_str_hf_NQ="100.0,,99,101,90.0,110.0,13:38:18,95.0,96.0,0,0,0,'
           '2026-10-09,纳斯达克指数期货,0";')   # high(90) < price(100), low(110) > price
    r2 = parse_futures_line(bad)
    assert r2["high"] is None and r2["low"] is None


def test_symbol_prefix():
    """5/6 开头为沪市, 其余为深市。"""
    from collector.nasdaq_realtime import sh_sz
    assert sh_sz("513100") == "sh513100"
    assert sh_sz("159941") == "sz159941"
    assert sh_sz("159696") == "sz159696"


# ==================================================================== 公平净值与溢价
def _fake_series(rows):
    return pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]),
                         "close": [r[1] for r in rows]})


def test_fair_value_rolls_nav_forward_by_index(cfg, monkeypatch):
    """fair = nav(净值日) × NDX(最新)/NDX(净值日); 净值日与最新同日时 ratio=1。

    这是盘中最核心的一个数字: 它必须【只用】净值日及之前的净值 + 指数涨幅,
    不许出现净值日之后才发生的任何价格。
    """
    import collector.nasdaq_collector as nc
    import collector.nasdaq_realtime as rt
    monkeypatch.setattr(nc, "load_series",
                        lambda c, s: _fake_series([("2026-09-30", 100.0),
                                                   ("2026-10-07", 110.0)]))
    basis = {"513100": {"nav": 2.0, "nav_date": "2026-09-30", "official_rate": None}}
    fv = rt.fair_value(cfg, "513100", basis=basis)
    assert fv["fair"] == pytest.approx(2.0 * 110.0 / 100.0)     # 缺口 7 天 → 推平
    assert "推平" in fv["note"]

    basis2 = {"513100": {"nav": 2.0, "nav_date": "2026-10-07", "official_rate": None}}
    fv2 = rt.fair_value(cfg, "513100", basis=basis2)
    assert fv2["fair"] == pytest.approx(2.0)                    # 同日 → 不推
    assert fv2["note"] == ""


def test_intraday_lead_dual_basis(cfg, monkeypatch):
    """期指领先量必须同时给出两个口径, 并在分歧时如实标注(不武断选一个)。"""
    import collector.nasdaq_collector as nc
    import collector.nasdaq_realtime as rt
    monkeypatch.setattr(nc, "load_series",
                        lambda c, s: _fake_series([("2026-10-08", 31231.5)]))
    fut = pd.DataFrame([{"sym": "NQ", "name": "纳斯达克指数期货", "price": 31160.0,
                         "prev_close": 30969.5, "pct": 31160.0 / 30969.5 - 1.0,
                         "high": 31200.0, "low": 30900.0, "open": 31000.0,
                         "bid": 1, "ask": 1, "open_interest": 0,
                         "date": "2026-10-09", "time": "13:38"}])
    lead = rt.intraday_lead(cfg, fut)
    assert lead["nq_lead"] == pytest.approx(31160.0 / 30969.5 - 1.0, abs=1e-6)
    assert lead["nq_lead_daily"] == pytest.approx(31160.0 / 31231.5 - 1.0, abs=1e-6)
    assert lead["cross_check"]["lead_deviation"] > 0.005
    assert any("两个口径" in n for n in lead["notes"]), "分歧超过 0.5% 必须留痕"


def test_intraday_lead_handles_missing(cfg):
    """期指全缺时必须优雅降级(返 None + 说明), 不许抛异常。"""
    from collector.nasdaq_realtime import intraday_lead
    out = intraday_lead(cfg, pd.DataFrame())
    assert out["nq_lead"] is None and out["notes"]


# ==================================================================== 买入定价
def _picks(rows):
    return {"picks": rows, "buyable": rows, "rejected": [], "all": rows, "gate": {}}


def _row(code="513100", price=2.30, fair=2.00, prem=0.15, pct=0.97,
         anchor=0.15, sigma=0.02, n=60):
    """构造一行选池结果。

    默认让 `prem` 正好等于 `anchor`(z=0) —— 即"当前正是自身近期常态",
    这样倍率系数为 1.0, 股数可以手算, 断言不必依赖魔数。
    anchor/sigma 传 None 可模拟"regime 历史不足"的退路分支。
    """
    z = None if (anchor is None or not sigma) else (prem - anchor) / sigma
    return {"code": code, "name": f"ETF{code}", "price": price, "fair": fair,
            "premium": prem, "premium_pctile": pct, "premium_pctile_all": pct,
            "premium_anchor": anchor, "premium_sigma": sigma, "premium_z": z,
            "premium_regime_n": n, "nav_date": "2026-09-30", "nav_stale_days": 9}


@pytest.fixture
def flat_oversold(monkeypatch):
    """把超跌加成钉成 1.0, 让股数断言可以精确复算。"""
    import strategy.nasdaq_strategy as ns
    monkeypatch.setattr(ns, "_oversold_depth", lambda c, lookback=250: (0.0, 0.0))


def test_buy_target_price_formula(cfg, flat_oversold):
    """目标买入价 == 公平净值 × (1 + 目标溢价)。

    目标溢价 = max(anchor + target_q×σ, 当时溢价 − gap_cap)；NQ 只展示
    —— 【regime 相对口径】, 不再是固定的 premium_block。
    """
    from strategy.nasdaq_intraday import build_buys
    ic = cfg["nasdaq"]["intraday"]
    snap = {"lead": {"nq_lead": 0.02}}
    snapf = {"score_dca": 0.0}
    anchor, sigma, prem = 0.15, 0.02, 0.15
    res = build_buys(cfg, snap, _picks([_row(anchor=anchor, sigma=sigma, prem=prem)]),
                     snapf, spent_today=0.0)
    o = res["orders"][0]
    exp_prem = max(anchor + ic["target_q"] * sigma, prem - ic["gap_cap"])
    assert o["target_premium"] == pytest.approx(round(exp_prem, 4), abs=1e-4)
    # 公开的两个数字必须能相乘验算(否则简报看起来像算错了)
    assert o["target_price"] == pytest.approx(round(o["fair"] * (1 + o["target_premium"]), 4))
    # 现价 2.30 对应 15% 溢价 = anchor, 而目标在 anchor 之下 → 不可成交
    assert o["fillable"] is False and o["target_price"] < o["price"]


def test_buy_target_is_always_within_reach(cfg, flat_oversold):
    """★ 本次修复的核心: 目标买入价距现价不得超过可成交带宽。

    旧口径 fair×(1+3%) 在溢价 11% 的环境里给出 −6% 的目标价, 实测当日成交率 = 0.0%
    —— 字面意义上的"永远买不到"。新口径无论 regime 怎么漂移, 都必须落在一个
    能成交的带宽内(gap_cap), 这让"挂单"重新变成一个可执行的动作。
    """
    from strategy.nasdaq_intraday import build_buys
    ic = cfg["nasdaq"]["intraday"]
    for prem, anchor, sigma in ((0.15, 0.09, 0.015),   # 当前远超常态
                                (0.11, 0.10, 0.012),   # 略高于常态
                                (0.30, 0.09, 0.020),   # 极端暴涨(触发绝对熔断)
                                (0.01, 0.01, 0.005)):  # 常态
        fair = 2.00
        price = round(fair * (1 + prem), 4)          # 价格与溢价必须自洽
        res = build_buys(cfg, {"lead": {"nq_lead": 0.0}},
                         _picks([_row(price=price, fair=fair, prem=prem,
                                      anchor=anchor, sigma=sigma)]),
                         {"score_dca": 0.0}, spent_today=0.0)
        o = res["orders"][0]
        gap = o["price"] / o["target_price"] - 1.0
        assert o["target_premium"] >= prem - ic["gap_cap"] - 1e-6, \
            f"溢价 {prem:.0%} 的目标溢价 {o['target_premium']:.2%} 低于带宽下限"
        # 微调上限 ±1.5%, 所以最坏情况是 gap_cap + 微调
        assert gap <= ic["gap_cap"] + ic["nq_tilt_cap"] + 1e-4, \
            f"目标价距现价 {gap:.2%} 过远(溢价 {prem:.0%})"


def test_buy_regime_fallback_when_history_missing(cfg, flat_oversold):
    """拿不到 regime 历史时必须退回绝对阈值, 且如实标注口径来源。"""
    from strategy.nasdaq_intraday import build_buys
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}},
                     _picks([_row(prem=0.05, anchor=None, sigma=None)]),
                     {"score_dca": 0.0}, spent_today=0.0)
    o = res["orders"][0]
    assert o["target_premium_src"] == "fallback"
    assert o["target_premium"] == pytest.approx(0.03, abs=1e-4)   # premium_block


def test_buy_target_fillable_when_premium_cheap(cfg, flat_oversold):
    """现价溢价落在预算内 → 应判为"现价可成交"。"""
    from strategy.nasdaq_intraday import build_buys
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}},
                     _picks([_row(price=2.02, fair=2.00, prem=0.01)]),
                     {"score_dca": 0.0}, spent_today=0.0)
    assert res["orders"][0]["fillable"] is True


def test_buy_shares_within_budget_and_lot(cfg, flat_oversold):
    """当日总股数夹逼，展示预算等于实际计划金额。"""
    from strategy.nasdaq_intraday import build_buys
    for score in (-1.0, -0.5, 0.0, 0.5, 1.0):
        res = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks([_row()]),
                         {"score_dca": score}, spent_today=0.0)
        sh = res["orders"][0]["shares"]
        assert sh % 100 == 0, f"score={score} 股数 {sh} 非整手"
        if sh > 0:
            assert res["orders"][0]["amount"] <= res["budget_total"]


def test_buy_shares_respond_to_signal(cfg, flat_oversold):
    """因子越偏多 → 买得越多(否则"股数波动"就是假的, 只是被边界夹住)。"""
    from strategy.nasdaq_intraday import build_buys
    def s(score):
        return build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks([_row()]),
                          {"score_dca": score}, spent_today=0.0)["orders"][0]["shares"]
    assert s(-0.5) <= s(0.0) < s(0.5), "倍率未随因子分变化"


def test_buy_zero_shares_reasons_are_distinct(cfg, flat_oversold):
    """买 0 股的三种原因必须可区分: 倍率 0 / 额度用完 / 预算不足 1 手。"""
    from strategy.nasdaq_intraday import build_buys
    p = _picks([_row()])
    a = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, p, {"score_dca": -1.0}, spent_today=0)
    assert a["orders"][0]["paused_reason"] == "mult_zero"
    b = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, p, {"score_dca": 0.0},
                   spent_today=10 ** 9)
    assert b["orders"][0]["paused_reason"] == "budget_used"


def test_buy_no_double_buy_same_day(cfg, flat_oversold):
    """今日已买金额 >= 预算 → 股数必须为 0(否则每半小时推一次就会买十次)。"""
    from strategy.nasdaq_intraday import build_buys
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks([_row()]),
                     {"score_dca": 0.0}, spent_today=0.0)
    budget = res["budget_total"]
    assert res["orders"][0]["shares"] > 0
    res2 = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks([_row()]),
                      {"score_dca": 0.0}, spent_today=budget)
    assert res2["orders"][0]["shares"] == 0


def test_buy_alternates_carry_no_size(cfg, flat_oversold):
    """备选只给目标价, 不许给数量 —— 同一底层买三只只是多付手续费。"""
    from strategy.nasdaq_intraday import build_buys
    rows = [_row(code="513100"), _row(code="159941", price=1.75, fair=1.55),
            _row(code="513300", price=2.85, fair=2.50)]
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks(rows),
                     {"score_dca": 0.0}, spent_today=0.0)
    assert len(res["orders"]) == 1 and len(res["alternates"]) == 2
    for a in res["alternates"]:
        assert a["shares"] == 0 and a["target_price"] is not None


def test_buy_missing_fair_degrades(cfg, flat_oversold):
    """没有公平净值时必须明说"无法定价", 不许拿现价凑一个目标价。"""
    from strategy.nasdaq_intraday import build_buys
    rows = [_row(fair=None), _row(code="159941", price=1.75, fair=1.55)]
    res = build_buys(cfg, {"lead": {"nq_lead": 0.0}}, _picks(rows),
                     {"score_dca": 0.0}, spent_today=0.0)
    bad = [x for x in res["alternates"] if x["code"] == "513100"][0]
    assert bad["target_price"] is None and "无法定价" in bad["reason"]


# ==================================================================== 卖出(波段)
@pytest.mark.parametrize("shares", [50, 100, 150, 200, 300])
@pytest.mark.parametrize("extreme", [False, True])
@pytest.mark.parametrize("fracs,trim_frac", [([0.4, 0.3], 0.3), ([2.0, 2.0], 2.0)])
def test_sell_small_positions_share_capacity(cfg, fake_atr, shares, extreme, fracs, trim_frac):
    from copy import deepcopy
    from collector.nasdaq_collector import load_pool
    from strategy.nasdaq_intraday import build_sells
    c = deepcopy(cfg)
    c["nasdaq"]["swing"].update(tp_frac=fracs, premium_trim_frac=trim_frac)
    hard = float(load_pool(c).get("premium_hard", 0.20))
    h = [{"code": "513100", "shares": shares, "avg_cost": 2.2, "peak": 2.3}]
    s = build_sells(c, _snap_etf(prem=hard + 0.05 if extreme else 0.01), h)["positions"][0]
    tr = s["tranches"]
    assert all(t["shares"] > 0 for t in tr)
    assert sum(t["allocation_shares"] for t in tr) == s["total_sell"] <= shares
    unassigned = shares - sum(t["shares"] for t in tr if t["kind"] != "移动止损")
    assert unassigned > 0
    trail = next(t for t in tr if t["kind"] == "移动止损")
    assert trail["allocation_shares"] == unassigned >= min(100, shares)
    assert trail["shares"] == shares
    if shares <= 100:
        assert [t["kind"] for t in tr] == ["移动止损"]


@pytest.mark.parametrize("snapf,enabled,reason", [
    ({"ok": False, "score_dca": 0.0}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": float("nan")}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": float("inf")}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": -float("inf")}, True, "factor_unavailable"),
    ({"ok": True}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": 0.0}, False, "dca_disabled"),
])
def test_buy_execution_gate_keeps_reference_prices(cfg, flat_oversold, snapf, enabled, reason):
    from copy import deepcopy
    from strategy.nasdaq_intraday import build_buys
    from live.nasdaq_intraday_brief import render_text
    c = deepcopy(cfg)
    c["nasdaq"]["dca"].update(enabled=enabled, mult_min=0.5)
    rows = [_row(), _row(code="159941")]
    b = build_buys(c, {"lead": {"nq_lead": 0.0}}, _picks(rows), snapf)
    o = b["orders"][0]
    assert o["shares"] == o["tier2_shares"] == 0
    assert o["paused_reason"] == reason
    assert o["reason"] and b["mult"]["mult"] == 0
    assert not o["floor_applied"]
    for x in b["orders"] + b["alternates"]:
        assert x["shares"] == 0
        assert x["target_price"] > 0 and x["tier2_price"] > 0
        assert x["target_price"] == pytest.approx(round(x["fair"] * (1 + x["target_premium"]), 4))
    text = render_text({"asof": "2026-10-09 10:00", "buys": b}, brief_mode="full")
    assert o["reason"] in text and "参考目标买入价" in text


@pytest.fixture
def fake_atr(monkeypatch):
    """把 ATR 钉成 0.10, 让止盈档可以手算。"""
    import strategy.nasdaq_strategy as ns

    def _tf(cfg, code):
        return pd.DataFrame({"date": pd.to_datetime(["2026-10-01", "2026-10-08"]),
                             "close": [2.0, 2.0], "atr": [0.10, 0.10]})
    monkeypatch.setattr(ns, "trend_frame", _tf)


def _snap_etf(code="513100", price=2.30, prem=0.15):
    return pd.DataFrame([{"code": code, "name": f"ETF{code}", "price": price,
                          "premium": prem, "premium_pctile": 0.97, "fair": 2.0,
                          "pct": 0.0, "nav_date": "2026-09-30"}])


def test_sell_tranches_never_exceed_holdings(cfg, fake_atr):
    """各档卖出股数之和必须【恒等于】持仓 —— 否则会发出无法执行的指令。"""
    from strategy.nasdaq_intraday import build_sells
    for sh in (300, 1000, 1700, 3000):
        for prem in (0.01, 0.09):
            h = [{"code": "513100", "name": "ETF", "shares": sh, "avg_cost": 2.20,
                  "peak": 2.30, "opened": "2026-10-01"}]
            res = build_sells(cfg, _snap_etf(prem=prem), h, buys=None)
            s = res["positions"][0]
            assert s["total_sell"] == sh, f"持仓 {sh} 溢价 {prem}: 卖出 {s['total_sell']}"


def test_sell_keeps_protective_stop_under_premium_stress(cfg, fake_atr, monkeypatch):
    """溢价极值触发"溢价减仓"时, 移动止损【必须】仍然存在。

    曾实现的版本从"剩余档"里扣减溢价减仓份额, 结果 0.4+0.3 的止盈档吃光剩余 30%,
    移动止损整档消失 —— 最需要防守的那一天反而没有止损。
    """
    from collector.nasdaq_collector import load_pool
    from strategy.nasdaq_intraday import build_sells
    pool = dict(load_pool(cfg))
    pool["premium_exit_policy"] = {"enabled": True, "threshold": .22, "fraction": .3}
    monkeypatch.setattr("collector.nasdaq_collector.load_pool", lambda c: pool)
    hard = float(load_pool(cfg).get("premium_hard", 0.20))
    h = [{"code": "513100", "name": "ETF", "shares": 2000, "avg_cost": 2.20,
          "peak": 2.30, "opened": "2026-10-01"}]
    # 用【绝对熔断线之上】的溢价触发减仓。旧测试写死 0.10, 那是 premium_hard 还是
    # 6% 的年代的值 —— 现在常态就有 8~11%, 写死数字会把"常态"误判成"极端"。
    res = build_sells(cfg, _snap_etf(prem=hard + 0.05), h, buys=None)
    kinds = [t["kind"] for t in res["positions"][0]["tranches"]]
    assert "溢价减仓" in kinds and "移动止损" in kinds
    trail = [t for t in res["positions"][0]["tranches"] if t["kind"] == "移动止损"][0]
    assert trail["shares"] > 0 and trail["protective"] is True


def test_sell_no_premium_trim_when_premium_normal(cfg, fake_atr):
    """溢价正常时不该有"溢价减仓"这一档。"""
    from strategy.nasdaq_intraday import build_sells
    h = [{"code": "513100", "name": "ETF", "shares": 2000, "avg_cost": 2.20,
          "peak": 2.30, "opened": "2026-10-01"}]
    res = build_sells(cfg, _snap_etf(price=2.24, prem=0.01), h, buys=None)
    assert "溢价减仓" not in [t["kind"] for t in res["positions"][0]["tranches"]]


def test_sell_tp_prices_follow_atr(cfg, fake_atr):
    """止盈价 == 成本 + k×ATR; 移动止损(atr_trail 口径) == 峰值 − trail×ATR。

    本用例测的是 **ATR 移动止损** 这条公式本身。生产默认已在 2026-10-20 切成
    `cost_floor`（成本 −10%，见 test_protective_stop_modes），所以这里显式钉住旧口径 ——
    否则测的就不是"公式对不对"，而是"生产今天选了哪种模式"。
    """
    from copy import deepcopy
    from strategy.nasdaq_intraday import build_sells
    cfg = deepcopy(cfg)
    cfg["nasdaq"]["swing"]["protective_stop_mode"] = "atr_trail"
    sw = cfg["nasdaq"]["swing"]
    h = [{"code": "513100", "name": "ETF", "shares": 1000, "avg_cost": 2.20,
          "peak": 2.30, "opened": "2026-10-01"}]
    res = build_sells(cfg, _snap_etf(price=2.24, prem=0.01), h, buys=None)
    tr = {t["kind"]: t for t in res["positions"][0]["tranches"]}
    for k, m in enumerate(sw["tp_atr_mult"], start=1):
        assert tr[f"止盈{k}"]["target_price"] == pytest.approx(round(2.20 + m * 0.10, 4))
    assert tr["移动止损"]["target_price"] == pytest.approx(
        round(2.30 - sw["trail_mult"] * 0.10, 4))


def test_sell_reference_uses_target_entry(cfg, fake_atr):
    """空仓时的参考止盈必须挂在【目标买入价】上, 而不是现价。"""
    from strategy.nasdaq_intraday import build_sells
    buys = {"orders": [{"code": "513100", "target_price": 2.10, "shares": 1500}]}
    res = build_sells(cfg, _snap_etf(price=2.30, prem=0.15), [], buys=buys)
    ref = res["reference"]
    assert ref["code"] == "513100" and ref["assumed_entry"] == 2.10
    assert "目标买入价" in ref["based_on"]
    # 止盈1 = 2.10 + 3×0.10
    assert ref["targets"][0]["price"] == pytest.approx(2.40, abs=1e-6)


# ==================================================================== 持仓台账
@pytest.fixture
def tmp_ledger(cfg, tmp_path, monkeypatch):
    import live.nasdaq_positions as np_
    from pathlib import Path
    monkeypatch.setattr(np_, "_path", lambda c: Path(tmp_path) / "positions.json")
    return np_


def test_ledger_weighted_avg_cost(cfg, tmp_ledger):
    p = tmp_ledger
    p.buy(cfg, "513100", 2000, 2.30)
    pos = p.buy(cfg, "513100", 1000, 2.00)
    assert pos["shares"] == 3000
    assert pos["avg_cost"] == pytest.approx((2000 * 2.30 + 1000 * 2.00) / 3000, abs=1e-4)
    assert pos["peak"] == 2.30


def test_ledger_refuses_oversell(cfg, tmp_ledger):
    p = tmp_ledger
    p.buy(cfg, "513100", 1000, 2.30)
    with pytest.raises(ValueError):
        p.sell(cfg, "513100", 1001, 2.40)


def test_ledger_sell_realizes_pnl_and_clears(cfg, tmp_ledger):
    p = tmp_ledger
    p.buy(cfg, "513100", 1000, 2.00)
    p.sell(cfg, "513100", 400, 2.50)
    st = p.load(cfg)
    assert st["positions"]["513100"]["shares"] == 600
    assert st["realized_cny"] == pytest.approx(400 * 0.50, abs=0.01)
    p.sell(cfg, "513100", 600, 2.50)
    assert p.get(cfg, "513100") is None


def test_ledger_today_orders_aggregates(cfg, tmp_ledger):
    p = tmp_ledger
    d = "2026-10-09"
    p.buy(cfg, "513100", 1000, 2.00, date=d)
    p.buy(cfg, "513100", 1000, 2.10, date=d)
    p.buy(cfg, "159941", 500, 1.50, date="2026-10-08")     # 非今日 → 不计
    tod = p.today_orders(cfg, date=d)
    assert tod["513100"]["buy_shares"] == 2000
    assert tod["513100"]["buy_amount"] == pytest.approx(1000 * 2.00 + 1000 * 2.10)
    assert "159941" not in tod


def test_ledger_peak_rolls_with_live_price(cfg, tmp_ledger, monkeypatch):
    """peak 必须能被实时价推高 —— 否则移动止损会因峰值停滞而失真。"""
    p = tmp_ledger
    p.buy(cfg, "513100", 1000, 2.00)
    import collector.nasdaq_collector as nc
    monkeypatch.setattr(nc, "load_etf_daily", lambda c, code: pd.DataFrame())
    st = p.refresh_peak(cfg, live={"513100": 2.44})
    assert st["positions"]["513100"]["peak"] == pytest.approx(2.44)
    st = p.refresh_peak(cfg, live={"513100": 2.10})
    assert st["positions"]["513100"]["peak"] == pytest.approx(2.44)   # 只升不降


# ==================================================================== 盘后执行检验
def test_execution_check_trigger_direction(cfg, tmp_path, monkeypatch):
    """止盈是"涨到"，移动止损是"跌破" —— 方向必须分开判。

    早期实现对两者都用"当日最高 ≥ 目标"来判, 结果移动止损恒为真(最高价当然在止损价之上),
    整张表看起来"全部触发"。这是一个会把复盘结论完全带反的错误。
    """
    import json
    from pathlib import Path
    import strategy.nasdaq_review as rv
    import collector.nasdaq_collector as nc

    monkeypatch.setattr(rv, "_dir", lambda c, sub: Path(tmp_path) / sub)
    monkeypatch.setattr(nc, "load_etf_daily", lambda c, code: pd.DataFrame(
        [{"date": pd.Timestamp("2026-10-09"), "low": 2.20, "high": 2.50, "close": 2.30}]))

    d = Path(tmp_path) / "intraday"
    d.mkdir(parents=True, exist_ok=True)
    (d / "2026-10-09.json").write_text(json.dumps([{
        "ts": "2026-10-09 14:30", "pushed": True, "code": "513100",
        "target": 2.30, "shares": 1500,
        "sells": [{"code": "513100", "tranches": [
            {"kind": "止盈1", "side": "above", "price": 2.40, "shares": 600},
            {"kind": "止盈2", "side": "above", "price": 2.60, "shares": 400},
            {"kind": "移动止损", "side": "below", "price": 2.25, "shares": 500},
            {"kind": "溢价减仓", "side": "now", "price": 2.30, "shares": 500}]}],
    }], ensure_ascii=False), encoding="utf-8")

    res = rv.intraday_execution_check(cfg, "2026-10-09")
    assert res["ok"] is True
    b = res["buy"][0]
    assert b["filled"] is True and b["miss_pct"] == pytest.approx(2.20 / 2.30 - 1, abs=1e-4)
    trig = {(s["kind"], s["target"]): s["triggered"] for s in res["sell"]}
    assert trig[("止盈1", 2.40)] is True       # 最高 2.50 ≥ 2.40
    assert trig[("止盈2", 2.60)] is False      # 最高 2.50 < 2.60
    assert trig[("移动止损", 2.25)] is True    # 最低 2.20 ≤ 2.25
    assert trig[("溢价减仓", 2.30)] is True    # 即时单


def test_execution_check_missing_audit_is_honest(cfg, tmp_path, monkeypatch):
    """没有审计文件时必须说"无法判定", 而不是给一个看起来正常的空结论。"""
    from pathlib import Path
    import strategy.nasdaq_review as rv
    monkeypatch.setattr(rv, "_dir", lambda c, sub: Path(tmp_path) / sub)
    res = rv.intraday_execution_check(cfg, "1999-01-01")
    assert res["ok"] is False and "无" in res["reason"]


# ==================================================================== 端到端自洽
def test_plan_invariants_end_to_end(nasdaq_sample):
    """在固定行情与持仓下验证完整的计划和买卖档位。"""
    from strategy.nasdaq_intraday import plan
    frame = _snap_etf().assign(date="2026-10-09", volume=100., time="10:30:00")
    p = plan(nasdaq_sample, snap={"asof": "2026-10-09 10:30", "etf": frame}, strict=True)
    assert p["buys"]["orders"] and p["sells"]["positions"]
    for o in p["buys"]["orders"]:
        assert o["target_price"] == pytest.approx(
            round(o["fair"] * (1 + o["target_premium"]), 4), abs=1e-4)
        assert o["shares"] % 100 == 0
        assert 0 <= o["shares"] <= nasdaq_sample["nasdaq"]["intraday"]["share_max"]
    for s in p["sells"]["positions"]:
        assert s["total_sell"] == s["shares"], "卖出档合计必须等于持仓"
        assert all(t["shares"] % 100 == 0 for t in s["tranches"])


def test_plan_uses_strict_factor_panel(nasdaq_sample, monkeypatch):
    """盘中计划也必须用 strict=True 的因子面板 —— 未来函数在盘中同样是致命的。"""
    import strategy.nasdaq_factors as nf
    seen = {}

    def _snap(c, strict=False):
        seen["strict"] = strict
        return {"ok": False, "error": "test"}
    monkeypatch.setattr(nf, "latest_snapshot", _snap)
    from strategy.nasdaq_intraday import plan
    plan(nasdaq_sample, snap={"asof": "2026-10-09 09:00"}, strict=True)
    assert seen.get("strict") is True


@pytest.mark.parametrize("snapf,enabled,reason", [
    ({"ok": False, "error": "missing panel", "score_dca": 0.0}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": float("nan")}, True, "factor_unavailable"),
    ({"ok": True, "score_dca": 0.0}, False, "dca_disabled"),
])
def test_plan_blocks_buy_execution_with_reference(cfg, monkeypatch, fake_atr,
                                                 snapf, enabled, reason):
    """完整 plan 入口保留定价并阻断买入，隔离网络和实盘账本。"""
    from copy import deepcopy
    from strategy import nasdaq_factors as nf, nasdaq_strategy as ns
    from live import nasdaq_positions as pos
    from strategy.nasdaq_intraday import plan
    monkeypatch.setattr('strategy.nasdaq_intraday.update_pause_streak', lambda *a: 0)
    c = deepcopy(cfg)
    c["nasdaq"]["dca"]["enabled"] = enabled
    seen = []

    def factors(c, strict):
        seen.append(strict)
        return snapf

    import collector.nasdaq_collector as nc
    monkeypatch.setattr(nc, "premium_regime", lambda *a, **kw: {'anchor': .15, 'sigma': .02, 'z': 0., 'n': 60})
    monkeypatch.setattr(nf, "latest_snapshot", factors)
    monkeypatch.setattr(ns, "select_etfs", lambda c, d, **kw: _picks([_row()]))
    monkeypatch.setattr(pos, "load", lambda c: {})
    monkeypatch.setattr(pos, "today_orders", lambda c, st: {})
    monkeypatch.setattr(pos, "refresh_peak", lambda c, **kw: kw["st"])
    monkeypatch.setattr(pos, "holdings", lambda c, st: [])
    frame = _snap_etf().assign(date="2026-10-09", volume=100., time="10:30:00")
    p = plan(c, snap={"asof": "2026-10-09 10:30", "etf": frame, "lead": {}}, strict=True)
    assert seen == [True]
    o = p["buys"]["orders"][0]
    assert o["shares"] == o["tier2_shares"] == 0
    assert o["paused_reason"] == reason
    assert o["target_price"] > 0 and o["tier2_price"] > 0


@pytest.mark.parametrize('z,premium,reason', [
    (2.6, .15, 'add_over_z'), (8, .25, 'premium_over_cap'),
    (-1, .08, None), (.5, .11, 'premium_not_cheap')])
def test_two_layer_buy(cfg, flat_oversold, z, premium, reason):
    from strategy.nasdaq_intraday import build_buys
    r = _row(prem=premium, anchor=premium-z*.02, sigma=.02,
             price=2*(1+premium))
    b = build_buys(cfg, {'trend': {'score': 1., 'components': {}}},
                   _picks([r]), {'score_dca': 0.})
    o = b['orders'][0]
    assert o['paused_reason'] == reason
    assert b['gap_cap_eff'] == pytest.approx(cfg['nasdaq']['intraday']['gap_cap'] * .2)
    if reason == 'premium_over_cap':
        assert o['base_shares'] == o['add_shares'] == o['tier2_shares'] == 0
    else:
        assert o['base_shares'] > 0 and o['base_order_type'] == 'market'
        # 金额必须从配置读, 不能写死 4000 —— 专项建仓期 daily_amount 会变(见 #18 口径混层)
        amt = cfg['nasdaq']['dca']['daily_amount']
        smin = cfg['nasdaq']['intraday']['share_min']
        expected = int(amt*.6 * max(.5, min(1.2, 1-.4*z)) / o['price'] // 100)*100
        assert o['base_shares'] == max(expected, smin - o['add_shares'])
        assert (o['add_shares'] > 0) == (z < 0)
        if z < 0:
            assert o['add_shares'] == int(amt*.4*.5/o['target_price']//100)*100
            assert o['tier2_price'] <= o['target_price']
    from live.nasdaq_intraday_brief import render_text
    text = render_text({'buys': b}, brief_mode="full")
    assert all(x in text for x in ['底仓', '加仓档', 'trend_score', 'ma50', 'ma250',
                                   'donchian', 'er', 'vix', 'news', 'crowding', 'a_rel'])


def test_pause_streak_trading_days(tmp_path, cfg, monkeypatch):
    from copy import deepcopy
    import strategy.nasdaq_factors as nf
    from strategy.nasdaq_intraday import update_pause_streak
    dates = pd.to_datetime(['2026-09-30', '2026-10-08', '2026-10-09', '2026-10-12'])
    monkeypatch.setattr(nf, '_a_share_dates', lambda c: dates)
    c = deepcopy(cfg); c['paths']['nasdaq_dir'] = str(tmp_path)
    assert update_pause_streak(c, '2026-09-30', 'premium_over_z') == 1
    assert update_pause_streak(c, '2026-09-30 14:30', 'premium_over_z') == 1
    assert update_pause_streak(c, '2026-10-08', 'premium_over_cap') == 2
    assert update_pause_streak(c, '2026-10-09', 'premium_not_cheap') == 0
    assert update_pause_streak(c, '2026-10-12', 'premium_over_z') == 1
    assert update_pause_streak(c, '2026-10-08', 'premium_over_z') == 0
    import json
    assert json.loads((tmp_path/'state/pause_streak.json').read_text())['date'] == '2026-10-12'


def test_streak_alert_visible(cfg, flat_oversold):
    from strategy.nasdaq_intraday import build_buys
    from live.nasdaq_intraday_brief import render_text
    b = build_buys(cfg, {}, _picks([_row(prem=.25)]), {'score_dca': 0})
    b['paused_streak_days'] = 5
    text = render_text({'buys': b}, brief_mode="full")
    assert '⚠️ 已连续 5 个交易日未买入' in text and 'premium_over_cap' in text


def test_two_layer_audit_keeps_components(tmp_path, cfg, flat_oversold, monkeypatch):
    from strategy.nasdaq_intraday import build_buys
    from live.nasdaq_intraday_brief import save_audit
    from strategy.nasdaq_trend_state import COMPONENTS
    from copy import deepcopy
    import json
    c = deepcopy(cfg); c['paths']['nasdaq_dir'] = str(tmp_path)
    trend = {'score': .2, 'components': dict.fromkeys(COMPONENTS, .2), 'n_components': 8}
    b = build_buys(c, {'trend': trend}, _picks([_row(prem=.13)]), {'score_dca': 0})
    save_audit(c, {'asof': '2026-10-09 10:00', 'buys': b})
    rec = json.loads(next((tmp_path/'intraday').glob('*.json')).read_text())[0]
    assert rec['trend'] == trend
    assert rec['base_shares'] > 0
    assert rec['shares'] == rec['add_shares'] == b['orders'][0]['add_shares']
    assert round(rec['fair']*(1+rec['target_premium']),4) == rec['target']


@pytest.mark.parametrize('z,premium,daily,expected', [
    (.5, .11, 3000, 600), (-1., .08, 4000, None),
    (-1., .08, 50000, 3000), (2.6, .15, 4000, 600), (8., .25, 4000, 0),
])
def test_total_share_clamp_acceptance(cfg, flat_oversold, z, premium, daily, expected):
    from copy import deepcopy
    from strategy.nasdaq_intraday import build_buys
    c = deepcopy(cfg)
    c['nasdaq']['dca']['daily_amount'] = daily
    # 夹逼用例自带口径: 显式钉 share_min/share_max, 不继承生产配置。
    # 理由同 #18: 生产 share_max 会随建仓期变(2026-10-22 由 3000 提到 5000),
    # 若断言跟着生产值走, 一次调参就会把"夹逼逻辑是否正确"这件事测丢。
    c['nasdaq']['intraday'].update(share_min=600, share_max=3000)
    r = _row(prem=premium, anchor=premium-z*.02, sigma=.02,
             price=2*(1+premium))
    b = build_buys(c, {'trend': {'score': 0., 'components': {}}},
                   _picks([r]), {'score_dca': 0.})
    o = b['orders'][0]
    assert o['shares'] == o['base_shares'] + o['add_shares']
    assert all(o[k] % 100 == 0 for k in ['shares','base_shares','add_shares'])
    if expected is not None:
        assert o['shares'] == expected
    if not expected == 0:
        assert 600 <= o['shares'] <= 3000
        if z >= 0 or daily == 50000:
            assert o['add_shares'] == 0
        else:
            assert o['base_shares'] > 0 and o['add_shares'] > 0
    assert b['budget_total'] == o['amount'] == o['budget_left']
    assert b['budget_total'] == round(o['base_shares']*o['price'] + o['add_shares']*o['target_px_add'], 2)


def test_total_share_clamp_cuts_add_first(cfg, flat_oversold):
    from copy import deepcopy
    from strategy.nasdaq_intraday import build_buys, _round_lot
    c = deepcopy(cfg); c['nasdaq']['dca']['daily_amount'] = 10000
    c['nasdaq']['intraday'].update(base_frac=.4, add_frac=.6)
    # 显式钉 3000: 这个用例测的是"超额时先砍加仓档", 需要总额真的超上限。
    # 跟着生产 share_max 走的话, 一旦提到 5000 就变成"没超额", 用例静默失去意义。
    c['nasdaq']['intraday']['share_max'] = 3000
    r = _row(prem=.08, anchor=.10, sigma=.02, price=2.16)
    o = build_buys(c, {'trend': {'score': 0}}, _picks([r]), {'score_dca': 0})['orders'][0]
    assert o['shares'] == 3000
    assert o['base_shares'] == _round_lot(10000 * .4 * 1.2 / r['price'])
    assert o['add_shares'] == 3000-o['base_shares'] > 0


def test_share_floor_is_not_reapplied_after_spending(cfg, flat_oversold):
    from copy import deepcopy
    from strategy.nasdaq_intraday import build_buys
    c = deepcopy(cfg); c['nasdaq']['dca']['daily_amount'] = 100
    args = (c, {'trend': {'score': 0}}, _picks([_row()]), {'score_dca': 0})
    first = build_buys(*args)
    assert first['orders'][0]['shares'] == 600
    assert build_buys(*args, spent_today=first['budget_total'])['orders'][0]['shares'] == 0
