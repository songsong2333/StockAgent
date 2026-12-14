"""候选池、单标的预算、负成本与历史截断的可复现验收。"""
from copy import deepcopy

import pandas as pd
import pytest

from common import load_config
from strategy.nasdaq_strategy import select_etfs, dca_plan, choose_etf


@pytest.fixture
def cfg():
    return deepcopy(load_config())


@pytest.fixture
def market(monkeypatch):
    import collector.nasdaq_collector as nc
    pool = {"max_select": 3, "premium_hard": .20, "premium_veto_z": 2.5,
            "candidates": [{"code": c, "name": c} for c in
                           ["159941", "513100", "513110", "513300", "159632"]]}
    monkeypatch.setattr(nc, "load_pool", lambda c: pool)
    regimes = {
        "159941": {"anchor": .14, "sigma": .02, "z": 0., "n": 60},
        "513100": {"anchor": .14, "sigma": .02, "z": 1., "n": 60},
        "513110": {"anchor": .07, "sigma": .02, "z": 1.5, "n": 60},
    }
    monkeypatch.setattr(nc, "premium_regime", lambda c, code, **kw:
                        regimes.get(code, {"anchor": .08, "sigma": .02, "z": 0., "n": 60}))
    monkeypatch.setattr(nc, "premium_percentile", lambda *a, **kw: .99)
    return pd.DataFrame([{"date": "2026-10-09", "code": code, "name": code,
                          "price": 2., "premium": premium} for code, premium in
                         [("159941", .14), ("513100", .16), ("513110", .10),
                          ("513300", .11), ("159632", .12), ("888888", .09)]])


def holds(*codes):
    return [{"code": c, "shares": 300} for c in codes]


@pytest.mark.parametrize("held,expected", [
    (["159941", "513100"], ["513110", "159941", "513100"]),
    ([], ["513110", "513300", "159632"]),
    (["159941", "513100", "513300", "159632"], ["513110", "513300", "159632"]),
    (["888888", "513100"], ["888888", "513110", "513100"]),
    (["999999", "513100"], ["513110", "513100"]),
])
def test_candidate_union(cfg, market, held, expected):
    sel = select_etfs(cfg, market, holdings=holds(*held), asof="2026-10-09")
    assert [p["code"] for p in sel["picks"]] == expected


def test_absolute_premium_beats_z_and_whole_budget(cfg, market, monkeypatch):
    import strategy.nasdaq_strategy as ns
    monkeypatch.setattr(ns, "_oversold_depth", lambda c, **kw: (0., 0.))
    cfg["nasdaq"]["dca"]["daily_amount"] = 4000
    sel = select_etfs(cfg, market, holdings=holds("159941", "513100"))
    # z 排序会选 159941(z=0)，绝对溢价排序应选 513110(10%, z=1.5)。
    assert min(sel["picks"], key=lambda p: p["premium_z"])["code"] == "159941"
    d = dca_plan(cfg, {"ok": True, "score_dca": 0.}, sel)
    assert d["chosen"]["code"] == "513110"
    assert len([p for p in d["per_etf"].values() if p["amount"] > 0]) == 1
    assert d["per_etf"]["513110"]["mult"] == .5
    assert d["total_amount"] == 2000 == 4000 * .5
    assert d["picks"] == sel["picks"]


def test_tie_break_by_input_order(cfg):
    rows = [{"code": "513100", "premium": .10, "premium_z": 1.},
            {"code": "513110", "premium": .10, "premium_z": -.5},
            {"code": "159941", "premium": .08, "premium_z": 2.5}]
    assert choose_etf(cfg, rows)["code"] == "159941"
    assert choose_etf(cfg, [rows[-1]])["code"] == "159941"
    # 同溢价不再用 z 排序；保持输入次序。
    assert choose_etf(cfg, rows[:2])["code"] == "513100"


@pytest.mark.parametrize("entry", [-121.122, 0.])
@pytest.mark.parametrize("premium", [.10, .25])
def test_repaid_cost_only_protective_trail(cfg, monkeypatch, entry, premium):
    import strategy.nasdaq_strategy as ns
    from strategy.nasdaq_intraday import build_sells
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: pd.DataFrame({"atr": [.0248]}))
    h = [{"code": "513100", "shares": 300, "avg_cost": entry, "peak": 2.398}]
    s = build_sells(cfg, pd.DataFrame([{"code": "513100", "price": 2.398,
                                       "premium": premium}]), h)
    p = s["positions"][0]
    assert p["pnl_pct"] is None
    assert [t["kind"] for t in p["tranches"]] == ["移动止损"]
    assert p["tranches"][0]["shares"] == 300
    assert p["tranches"][0]["target_price"] == 2.274
    assert all(t["target_price"] > 0 for t in p["tranches"])
    assert not any(t["hit"] and t["dist_pct"] < -.5 for t in p["tranches"])
    assert "摊薄成本非正(已回本)，仅保留保护性移动止损" in s["notes"][0]


def test_tp_config_and_arithmetic(cfg, monkeypatch):
    import strategy.nasdaq_strategy as ns
    from strategy.nasdaq_intraday import build_sells
    assert cfg["nasdaq"]["swing"]["tp_atr_mult"] == [3., 6.]
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: pd.DataFrame({"atr": [.0248]}))
    s = build_sells(cfg, pd.DataFrame([{"code": "513100", "price": 2.398, "premium": .10}]),
                    [{"code": "513100", "shares": 3000, "avg_cost": 2.2, "peak": 2.398}])
    t = s["positions"][0]["tranches"]
    assert t[0]["target_price"] == 2.2744 == 2.2 + 3 * .0248
    assert t[1]["target_price"] == pytest.approx(2.3488)


def test_future_ndx_cannot_change_daily_or_intraday(nasdaq_sample):
    """在隔离的样本中追加未来 bar，比较完整输出。"""
    from collector.nasdaq_collector import nasdaq_dir
    from strategy.nasdaq_strategy import run
    from strategy.nasdaq_factors import latest_snapshot
    from strategy.nasdaq_intraday import build_buys
    from strategy.nasdaq_trend_state import trend_state
    from live.nasdaq_brief import build_brief
    cfg = nasdaq_sample
    snap = latest_snapshot(cfg)
    day = snap["asof"]
    def evaluate():
        factors = latest_snapshot(cfg)
        res = run(cfg, snapshot=factors)
        intraday = build_buys(cfg, {"asof": day, "trend": trend_state(cfg, day, factors)},
                              res["selection"], factors)
        return res, intraday, build_brief(cfg, res, brief_mode="full")["text"]
    before = evaluate()
    path = nasdaq_dir(cfg) / "idx_NDX.parquet"
    ndx = pd.read_parquet(path)
    bar = ndx.iloc[-1].copy()
    bar["date"] = pd.Timestamp(day) + pd.Timedelta(days=365)
    for key in ["open", "high", "low", "close"]:
        if key in bar:
            bar[key] = 1e9
    pd.concat([ndx, bar.to_frame().T], ignore_index=True).to_parquet(path, index=False)
    assert evaluate() == before


@pytest.mark.parametrize("score", [None, float("nan"), float("inf")])
def test_daily_missing_factor_keeps_zero_execution(cfg, market, monkeypatch, score):
    import strategy.nasdaq_strategy as ns
    monkeypatch.setattr(ns, "_oversold_depth", lambda c, **kw: (0., 0.))
    sel = select_etfs(cfg, market, holdings=holds("159941", "513100"))
    d = dca_plan(cfg, {"ok": True, "score_dca": score}, sel)
    assert d["paused"] and d["total_amount"] == 0
    assert "不可用" in d["reason"]


def test_missing_atr_still_protects_repaid_position(cfg, monkeypatch):
    import strategy.nasdaq_strategy as ns
    from strategy.nasdaq_intraday import build_sells
    monkeypatch.setattr(ns, "trend_frame", lambda *a, **kw: pd.DataFrame())
    s = build_sells(cfg, pd.DataFrame([{"code": "513100", "price": 2.398, "premium": .10}]),
                    [{"code": "513100", "shares": 300, "avg_cost": -121.122, "peak": 2.398}])
    assert [t["kind"] for t in s["positions"][0]["tranches"]] == ["移动止损"]
    assert s["positions"][0]["tranches"][0]["shares"] == 300


def test_shared_brief_sections_and_fill_command(cfg, market, monkeypatch):
    import strategy.nasdaq_strategy as ns
    from strategy.nasdaq_intraday import build_buys
    from live.nasdaq_intraday_brief import render_text, sell_sections
    from live.nasdaq_brief import build_brief
    monkeypatch.setattr(ns, "_oversold_depth", lambda c, **kw: (0., 0.))
    sel = select_etfs(cfg, market, holdings=holds("159941", "513100"))
    for p in sel["picks"]:
        p["fair"] = p["price"] / (1 + p["premium"])
    snap = {"ok": True, "score_dca": 0.}
    dca = dca_plan(cfg, snap, sel)
    buys = build_buys(cfg, {}, sel, snap)
    sells = {"positions": [{"code": "513100", "shares": 300, "avg_cost": -121.122,
                             "pnl_pct": None, "tranches": []}]}
    daily = build_brief(cfg, {"selection": sel, "dca": dca, "buys": buys,
                              "sells": sells}, brief_mode="full")["text"]
    intraday = render_text({"buys": buys, "sells": sells}, brief_mode="full")
    for text in [daily, intraday]:
        assert "候选池" in text and "已回本" in text
        assert "📝 成交后回填：python scripts/nasdaq_pos.py buy 513110" in text
        assert "-101" not in text
    assert "你的持仓 · 波段卖出" in daily
    assert sell_sections(sells)[0].replace("**", "") in daily
    for p in sel["picks"]:
        p["premium_z"] = 3.
    # 展示/全池 z 全拦均只影响加仓；最低绝对溢价仍是底仓标的。
    outside = build_buys(cfg, {}, sel, snap)
    assert outside["chosen"]["code"] == "513110"
    assert outside["orders"][0]["base_shares"] > 0 and outside["orders"][0]["add_shares"] == 0
    for p in sel["all"]:
        p["premium_z"] = 3.
    stopped = build_buys(cfg, {}, sel, snap)
    assert stopped["chosen"]["code"] == "513110"
    assert stopped["orders"][0]["base_shares"] > 0 and stopped["orders"][0]["add_shares"] == 0
    assert "成交后回填" in render_text({"buys": stopped}, brief_mode="full")
