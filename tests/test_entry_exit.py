"""确定性进出场(v2 趋势跟踪)单测: 合成数据, 确定性, 无网络/无数据文件。

覆盖: 效率比/ATR 纯函数性质 + backtest_trend_follow 在"上涨→崩跌"合成序列上
能进场并用移动止损离场, 且不出现未来函数(入场时间 <= 离场时间)。
"""
import numpy as np
import pandas as pd

from strategy.entry_exit import (
    efficiency_ratio, atr, backtest_trend_follow,
    daily_uptrend_state, daily_below_short_state,
)


def test_daily_state_uses_previous_session_and_skips_missing_dates():
    days = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    daily = pd.DataFrame({"date": days, "close": [10, 12, 8, 11]})
    bars = pd.DataFrame({"date": pd.to_datetime([
        "2025-01-02 10:30", "2025-01-03 14:00", "2025-01-06 10:30",
        "2025-01-06 14:00", "2025-01-07 10:30", "2025-01-08 10:30"])})
    assert daily_uptrend_state(bars, daily, 1, 2).tolist() == [False, False, True, True, False, False]
    assert daily_below_short_state(bars, daily, 2).tolist() == [False, False, False, False, True, False]


# ---------- 纯函数 ----------
def test_efficiency_ratio_trend_vs_chop():
    up = pd.Series(np.linspace(100, 200, 60))
    er_up = efficiency_ratio(up, 30).iloc[-1]
    assert er_up > 0.95                       # 单边趋势 ≈ 1
    chop = pd.Series(100 + np.tile([0, 1, 0, -1], 30))
    er_chop = efficiency_ratio(chop, 30).iloc[-1]
    assert er_chop < er_up                    # 震荡 < 趋势


def test_atr_positive():
    df = pd.DataFrame({
        "high": [10, 11, 12, 11, 13, 12, 14, 13] * 3,
        "low":  [9, 10, 11, 10, 12, 11, 13, 12] * 3,
        "close": [9.5, 10.5, 11.5, 10.5, 12.5, 11.5, 13.5, 12.5] * 3,
    })
    a = atr(df, 14)
    assert (a.dropna() > 0).all()


# ---------- 合成 60min: 上涨(可进) → 崩跌(移动止损离场) ----------
def _make_min(n_days=130, crash_frac=0.90):
    ts = []
    for d in pd.date_range("2024-01-01", periods=n_days, freq="B"):
        for hh in ("10:30", "11:30", "14:00", "15:00"):
            ts.append(pd.Timestamp(d.date()) + pd.Timedelta(hh + ":00"))
    n = len(ts)
    crash = int(n * crash_frac)
    rng = np.random.default_rng(0)
    # 先单边涨(带小噪声, 留足日线MA60生效后的进场窗口), 后急跌触发移动止损
    rets = list(0.0018 + rng.normal(0, 0.0006, crash)) + [-0.014] * (n - crash)
    close = 100 * np.cumprod([1 + r for r in rets])
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    vol = np.full(n, 1e6)
    return pd.DataFrame({"date": ts, "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol})


_CFG = {"entry_exit": {
    "daily_ma_short": 20, "daily_ma_long": 60,
    "atr_period": 14,
    "donchian": 20, "er_n": 30, "er_min": 0.25, "atr_trail_mult": 3.0,
}}


def test_trend_follow_enters_and_stops_out():
    m = _make_min()
    res = backtest_trend_follow(m, m, _CFG)          # market 用自身(同为上涨, 闸门通过)
    tr = res["trades"]
    assert len(tr) >= 1, "应在上涨段产生至少一笔进场"
    # 崩跌后应有移动止损离场
    assert (tr["reason"].isin(["trail", "dailyweak", "eod"])).all()
    # 无未来: 每笔入场 <= 离场
    assert (pd.to_datetime(tr["entry_date"]) <= pd.to_datetime(tr["exit_date"])).all()


# ---------- generate_live_signals: src=etf 红利防守信号路径(合成数据, 无网络) ----------
def test_live_signals_defense_etf_path(tmp_path):
    """红利100(src=etf)从 ETF 日线缓存(def_<code>.parquet)出日线趋势信号, 不依赖指数武器库。"""
    min_dir = tmp_path / "index_min"
    daily_dir = tmp_path / "index_daily"
    min_dir.mkdir(); daily_dir.mkdir()
    # 合成 200 个交易日的温和上涨 ETF 日线(红利风格: 低波慢牛), 足以越过 MA60/ER30 warmup
    n = 200
    dates = pd.date_range("2025-01-02", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 1.0 * np.cumprod(1 + 0.0015 + rng.normal(0, 0.002, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    etf_daily = pd.DataFrame({"date": dates, "open": open_, "high": high,
                              "low": low, "close": close, "volume": np.full(n, 1e6)})
    etf_daily.to_parquet(min_dir / "def_515180.parquet", index=False)

    cfg = {"paths": {"index_min_dir": str(min_dir), "index_daily_dir": str(daily_dir)},
           "entry_exit": {**_CFG["entry_exit"], "market": "sh000300", "crash_ma_long": 200,
                          "portfolio": [
                              {"symbol": "515180", "name": "红利100", "freq": "daily",
                               "mode": "trend", "src": "etf", "etf": "515180",
                               "weight": 0.0, "role": "defense"},
                          ]}}
    from strategy.entry_exit import generate_live_signals, signals_to_text
    signals = generate_live_signals(cfg)
    assert len(signals) == 1
    s = signals[0]
    assert s["board"] == "红利100" and s["role"] == "defense"
    assert s["action"] in ("进场", "持有", "观望", "刚离场"), f"上涨序列不应无数据: {s}"
    assert s["close"] > 0
    if s["action"] == "持有":                      # 持仓中必须能算出移动止损位(回归: in_pos索引错位bug)
        assert isinstance(s["trail_stop"], float) and s["trail_stop"] > 0
    text = signals_to_text(signals)
    assert "红利100" in text


def test_live_signals_defense_etf_missing_data():
    """缓存缺失时降级为'无数据'而不是抛异常(与既有标的行为一致)。"""
    cfg = {"paths": {"index_min_dir": "/nonexistent_min", "index_daily_dir": "/nonexistent_daily"},
           "entry_exit": {**_CFG["entry_exit"], "market": "sh000300",
                          "portfolio": [
                              {"symbol": "515180", "name": "红利100", "freq": "daily",
                               "mode": "trend", "src": "etf", "etf": "515180",
                               "weight": 0.0, "role": "defense"},
                          ]}}
    from strategy.entry_exit import generate_live_signals
    signals = generate_live_signals(cfg)
    assert len(signals) == 1 and signals[0]["action"] == "无数据"


def test_trend_follow_no_entry_without_trend():
    # 纯震荡: ER 低 + 无方向 -> 不应频繁进场
    ts = []
    for d in pd.date_range("2024-01-01", periods=80, freq="B"):
        for hh in ("10:30", "11:30", "14:00", "15:00"):
            ts.append(pd.Timestamp(d.date()) + pd.Timedelta(hh + ":00"))
    n = len(ts)
    close = 100 + np.tile([0, 0.5, 0, -0.5], n // 4 + 1)[:n]     # 来回震荡
    open_ = np.concatenate([[100.0], close[:-1]])
    df = pd.DataFrame({"date": ts, "open": open_, "high": np.maximum(open_, close) * 1.001,
                       "low": np.minimum(open_, close) * 0.999, "close": close,
                       "volume": np.full(n, 1e6)})
    res = backtest_trend_follow(df, df, _CFG)
    # 震荡市要么不进, 进了也应是少数(抗whipsaw)
    assert len(res["trades"]) <= 3


def test_trend_follow_volume_filter_blocks_flat_volume():
    bars = _make_min()
    # 同一条趋势在没有放量时不能通过启用了放量确认的入口。
    assert not backtest_trend_follow(bars, bars, _CFG)["trades"].empty
    assert backtest_trend_follow(bars, bars, _CFG, vol_mult=1.2)["trades"].empty
