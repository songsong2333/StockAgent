"""保护性退出口径测试 —— `protective_stop_mode: cost_floor`（用户 2026-10-20 拍板）。

背景（实测，不是假设）：513110 峰值 2.6710（10-12 盘中高，用户从未在该价成交）− 5×ATR(0.213)
= 2.4578，而 10-20 收盘 2.498 ⇒ **距现价只剩 −1.62%**。再跌 1.6% 系统就会建议清仓 6,000 股，
而策略同时在每日定投 —— 「趋势交易的退出档」套在「定投核心仓」上，方向相反。

用户口径：「除非跌 10 个点，否则纳指不考虑清仓」。所以保护性退出改成 **成本 × (1−10%)**。
本文件守四条不变量：
  1. `cost_floor` 下止损 = 成本 × (1 + cost_stop_pct)，**不随峰值上移**；
  2. 止损仍然覆盖【触发时全部已确认可卖余仓】（#12 的教训，不能只保护一手）；
  3. 已回本持仓（cost ≤ 0）无法用成本线，必须回落到 ATR 口径并留痕，不能算出负价或 0 价；
  4. 配置写错（如正数）必须**报错**，不能静默变成"永远不触发"。
"""
from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def cfg():
    from common import load_config
    return load_config()


def _snap_etf(code="513110", price=2.498, prem=0.10):
    return pd.DataFrame([{"code": code, "name": f"ETF{code}", "price": price,
                          "premium": prem, "premium_pctile": 0.5, "fair": 2.27,
                          "pct": 0.0, "nav_date": "2026-10-16"}])


@pytest.fixture
def atr_fixed(monkeypatch):
    import strategy.nasdaq_strategy as ns

    def _tf(cfg, code):
        return pd.DataFrame({"date": pd.to_datetime(["2026-10-01", "2026-10-20"]),
                             "close": [2.6, 2.498], "atr": [0.0426, 0.0426]})
    monkeypatch.setattr(ns, "trend_frame", _tf)


def _stop(cfg, price=2.498, avg_cost=2.581, peak=2.671, shares=6000):
    from strategy.nasdaq_intraday import build_sells
    h = [{"code": "513110", "name": "ETF", "shares": shares,
          "avg_cost": avg_cost, "peak": peak, "opened": "2026-10-12"}]
    res = build_sells(cfg, _snap_etf(price=price), h, buys=None)
    pos = res["positions"][0]
    trail = [t for t in pos["tranches"] if t["kind"] == "移动止损"]
    assert len(trail) == 1, "保护性退出档必须存在且只有一档"
    return trail[0], res


def test_cost_floor_ignores_peak(cfg, atr_fixed):
    """止损只看成本，不看峰值 —— 峰值再高也不会把止损抬上来。"""
    stop, _ = _stop(load_swing(cfg), peak=2.671)
    pct = cfg["nasdaq"]["swing"]["cost_stop_pct"]
    assert stop["target_price"] == pytest.approx(round(2.581 * (1 + pct), 4))
    assert stop["basis"] == "cost" and stop["atr_mult"] is None
    # 与旧口径的差距必须显著，否则这次改动没有意义
    old = round(2.671 - 5.0 * 0.0426, 4)
    assert stop["target_price"] < old, "成本线止损必须低于峰值止损(给更多空间)"


def test_cost_floor_covers_all_confirmed_shares(cfg, atr_fixed):
    """#12：退出档必须覆盖触发时全部可卖余仓，不能只保护一手。"""
    stop, _ = _stop(load_swing(cfg), shares=6000)
    assert stop["shares"] == 6000
    assert stop["quantity_rule"] == "all_confirmed_remaining"


def test_cost_floor_triggers_only_below_cost(cfg, atr_fixed):
    """跌到 成本×(1+cost_stop_pct) 才算触发；今天 −3.2% 不该触发。

    阈值从配置读，不写死价格 —— `cost_stop_pct` 2026-10-21 由 −0.10 下调到 −0.20
    （−10% 在 NDX 上一年内 36% 概率被触发，是负期望止损，见方向文档 §3.5）。
    本用例同时验两侧边界，比原来"只验一个点"更严。
    """
    sw = load_swing(cfg)
    line = round(2.581 * (1 + cfg["nasdaq"]["swing"]["cost_stop_pct"]), 4)
    stop_now, _ = _stop(sw, price=2.498)
    assert stop_now["hit"] is False
    above, _ = _stop(sw, price=round(line * 1.01, 3))
    assert above["hit"] is False, "阈值线上方 1% 不许触发"
    below, _ = _stop(sw, price=round(line * 0.99, 3))
    assert below["hit"] is True, "阈值线下方 1% 必须触发"


def test_repaid_position_falls_back_to_atr(cfg, atr_fixed):
    """已回本(负成本)持仓无法用成本线 —— 必须回落 ATR 且留痕，不能算出负价。"""
    stop, res = _stop(load_swing(cfg), avg_cost=-121.474, shares=100, price=2.354)
    assert stop["target_price"] > 0 and stop["basis"] == "peak_atr"
    assert any("已回本" in n for n in res["notes"])


def test_bad_config_raises(cfg, atr_fixed):
    """正的 cost_stop_pct 会让止损永远不触发 —— 必须报错，不许静默。"""
    from strategy.nasdaq_intraday import build_sells
    bad = deepcopy(cfg)
    bad["nasdaq"]["swing"]["cost_stop_pct"] = 0.10
    with pytest.raises(ValueError):
        build_sells(bad, _snap_etf(), [{"code": "513110", "name": "ETF", "shares": 6000,
                                        "avg_cost": 2.581, "peak": 2.671}], buys=None)
    bad2 = deepcopy(cfg)
    bad2["nasdaq"]["swing"]["protective_stop_mode"] = "whatever"
    with pytest.raises(ValueError):
        build_sells(bad2, _snap_etf(), [], buys=None)


def load_swing(cfg):
    """生产配置的一份副本（明确当前口径），避免用例自己构造与生产不一致的参数。"""
    c = deepcopy(cfg)
    assert c["nasdaq"]["swing"]["protective_stop_mode"] == "cost_floor", \
        "生产口径应为 cost_floor（用户 2026-10-20 拍板）"
    return c
