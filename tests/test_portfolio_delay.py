"""延迟响应检验。使用刻意跨周末和季度的合成行情。"""
import pandas as pd
import pytest

from backtest.portfolio_delay import audit_delay


def _inputs(dates, prices, code="515180"):
    cfg = dict(capital=10_000, target_cagr=.10, max_drawdown=.15, etf_open_limits={},
               costs=dict(lot=100, commission=0., minimum=5., sell_tax=.001, slippage=0.))
    bars = {code: pd.DataFrame(dict(date=dates, open=prices, close=prices,
                                        raw_close=prices, raw_open=prices))}
    return cfg, bars


def test_delay_resizes_at_later_close_preserving_pre_oos_holdings():
    days = pd.bdate_range("2026-01-08", periods=6)
    cfg, bars = _inputs(days, [10., 20., 10., 20., 10., 10.])
    fixed = pd.DataFrame({"515180": [1., 0., 0., 0., 0., 0.]}, index=days)
    # 用无跳空限制的合成 ETF 测试手数和费用。另以空仓实验核对两组信号互不污染。
    results = audit_delay(cfg, bars, {}, fixed, fixed * 0, days[3])
    assert [(r["strategy"], r["delay"]) for r in results] == [
        ("baseline", 1), ("baseline", 2), ("adaptive", 1), ("adaptive", 2)]
    assert all(r["start"] == str(days[3].date()) for r in results)
    one, two = results[:2]
    # 延迟一天按第二天的收盘 20 元定量，周一以 10 元买入 500 股，周二以 20 元卖出。
    assert one["trades"] == 1 and one["fees"] == 5.
    assert one["total_return"] == pytest.approx(14990 / 9995 - 1)
    # 延迟两天，现金约束下周二以 20 元买入 400 股，周三以 10 元卖出。
    assert two["trades"] == 2 and two["fees"] == 10.
    assert two["total_return"] == pytest.approx(-.401)
    assert [r["passed"] for r in results] == [True, False, False, False]
    assert all(r["trades"] == 0 for r in results[2:])


def test_quarterly_rebalance_moves_with_targets_even_when_unchanged():
    days = pd.bdate_range("2026-03-26", periods=8)
    cfg, bars = _inputs(days, [10., 10., 10., 10., 18., 20., 21., 22.], "600001")
    cfg["costs"]["minimum"] = 0.
    fixed = pd.DataFrame({"600001": .5}, index=days)
    rows = audit_delay(cfg, bars, {"600001"}, fixed, fixed, days[1])
    # 500 股持有到第二季度，季度目标仍为 50%。顺延后各卖出一手，支付卖出税。
    assert [r["turnover"] for r in rows] == pytest.approx([.71, .72, .71, .72])
    assert [r["fees"] for r in rows] == pytest.approx([2.1, 2.2, 2.1, 2.2])


def test_unexecutable_end_signals_do_not_leak_into_history():
    days = pd.bdate_range("2026-01-08", periods=6)
    cfg, bars = _inputs(days, [10., 11., 12., 13., 14., 15.])
    fixed = pd.DataFrame({"515180": 0.}, index=days)
    expected = audit_delay(cfg, bars, {}, fixed, fixed, days[1])
    fixed.iloc[-2:] = 1.0
    assert audit_delay(cfg, bars, {}, fixed, fixed, days[1]) == expected
    assert audit_delay(cfg, bars, {}, fixed, fixed, days[-1]) == []
    with pytest.raises(ValueError, match="交易日历"):
        audit_delay(cfg, bars, {}, fixed, fixed.iloc[1:], days[1])
