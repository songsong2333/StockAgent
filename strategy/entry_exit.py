"""成长进攻与红利防守的趋势跟踪信号，以及纳指长均线避险信号。

趋势跟踪按前一交易日的日线过滤市场方向，以突破、趋势效率和可选放量确认进场。
信号基于已完成的 K 线，在下一根开盘执行。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import setup_logger

log = setup_logger("strategy.entry_exit")

# 往返成本(ETF: 佣金万2.5双边, 免印花税) ≈ 0.05%
DEFAULT_COST = 0.0005


# ============== 指标(纯 pandas, 无外部 TA 依赖) ==============
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _previous_daily_state(min_df: pd.DataFrame, daily_df: pd.DataFrame, state: pd.Series) -> pd.Series:
    """先在日线上滞后一个交易日，再映射到当日各根 60 分钟线。缺少对应日时不触发。"""
    days = pd.to_datetime(daily_df["date"]).dt.normalize()
    previous = state.fillna(False).set_axis(days).shift(1, fill_value=False)
    bar_days = pd.to_datetime(min_df["date"]).dt.normalize()
    return previous.reindex(bar_days, fill_value=False).reset_index(drop=True).rename("date")


def daily_uptrend_state(min_df: pd.DataFrame, daily_df: pd.DataFrame,
                        ma_short: int, ma_long: int) -> pd.Series:
    """前一交易日收盘和短均线均高于长均线。"""
    close = daily_df["close"]
    long_ma = close.rolling(ma_long).mean()
    up = (close > long_ma) & (close.rolling(ma_short).mean() > long_ma)
    return _previous_daily_state(min_df, daily_df, up)


def daily_below_short_state(min_df: pd.DataFrame, daily_df: pd.DataFrame, ma_short: int) -> pd.Series:
    """前一交易日收盘低于短均线。"""
    close = daily_df["close"]
    return _previous_daily_state(min_df, daily_df, close < close.rolling(ma_short).mean())


# ============== v2: 抗whipsaw 趋势跟踪(ER趋势质量过滤 + ATR移动止损) ==============
def efficiency_ratio(close: pd.Series, n: int = 30) -> pd.Series:
    """Kaufman 效率比: 净位移/路径总长 ∈[0,1]。接近1=单边趋势, 接近0=震荡。

    用作"趋势质量"过滤: 只在 ER 高(真趋势)时进场, 从源头砍掉震荡市的假突破 whipsaw。
    """
    net = (close - close.shift(n)).abs()
    path = close.diff().abs().rolling(n).sum()
    return net / path.replace(0, np.nan)


def backtest_trend_follow(min_df: pd.DataFrame, market_min_df: pd.DataFrame, cfg: dict,
                          donchian: int = None, er_n: int = None, er_min: float = None,
                          atr_mult: float = None, vol_mult: float = None,
                          cost: float = DEFAULT_COST) -> dict:
    """v2 趋势跟踪回测。进场=日线conviction(硬门槛)+Donchian突破+ER趋势质量(+可选放量确认);
    离场=ATR移动止损(最高收盘回撤 atr_mult×ATR)+日线转弱。让利润奔跑, 确认反转才走。

    参数缺省读 config.entry_exit(donchian/er_n/er_min/atr_trail_mult)。
    vol_mult: 非 None 时要求突破 bar 放量(volume > vol_mult×均量20), 即"放量才是真突破/主力进场"。
    无未来: 信号 bar i-1 评估, bar i 开盘执行; 日线用前一日状态。
    """
    ee = cfg["entry_exit"]
    donchian = donchian or ee.get("donchian", 20)
    er_n = er_n or ee.get("er_n", 30)
    er_min = ee.get("er_min", 0.35) if er_min is None else er_min
    atr_mult = atr_mult or ee.get("atr_trail_mult", 4.0)
    if vol_mult is None:
        vol_mult = ee.get("vol_mult_entry", None)     # 未配置=不启用放量确认
    d = min_df.copy().reset_index(drop=True)
    d["atr"] = atr(d, ee["atr_period"])
    from collector.index_min_collector import resample_daily
    daily_self = resample_daily(min_df)
    daily_mkt = resample_daily(market_min_df)
    d["c_dtrend"] = daily_uptrend_state(d, daily_self, ee["daily_ma_short"], ee["daily_ma_long"])
    d["c_market"] = daily_uptrend_state(d, daily_mkt, ee["daily_ma_short"], ee["daily_ma_long"])
    d["hard_gate"] = d["c_market"] & d["c_dtrend"]
    d["dc_prev"] = d["high"].shift(1).rolling(donchian).max()
    d["er"] = efficiency_ratio(d["close"], er_n)
    d["entry_sig"] = d["hard_gate"] & (d["close"] > d["dc_prev"]) & (d["er"] > er_min)
    if vol_mult is not None:                       # 放量确认: 突破须有量(主力进场代理)
        d["vol_ma"] = d["volume"].rolling(20).mean()
        d["entry_sig"] = d["entry_sig"] & (d["volume"] > vol_mult * d["vol_ma"])
    d["dailyweak"] = daily_below_short_state(d, daily_self, ee["daily_ma_short"])

    opens, lows, closes = d["open"].values, d["low"].values, d["close"].values
    atrs = d["atr"].values
    entries, weaks = d["entry_sig"].values, d["dailyweak"].values

    trades, pos = [], None
    in_pos = np.zeros(len(d), dtype=bool)        # 每根 bar 是否持仓(供实盘判断当前状态)
    for i in range(1, len(d)):
        sig = i - 1
        if pos is None:
            if entries[sig]:
                px = opens[i]
                if np.isfinite(px) and px > 0:
                    pos = {"entry_i": i, "entry_px": px, "entry_date": d["date"].iloc[i],
                           "hh_close": px}
        else:
            pos["hh_close"] = max(pos["hh_close"], closes[i - 1])     # 截至上一根的持仓期最高收盘
            atr_now = atrs[sig] if np.isfinite(atrs[sig]) else pos["entry_px"] * 0.02
            trail = pos["hh_close"] - atr_mult * atr_now
            exit_px, reason = None, None
            if lows[i] <= trail:
                exit_px, reason = trail, "trail"
            elif weaks[sig]:
                exit_px, reason = opens[i], "dailyweak"
            if exit_px is not None:
                ret = (exit_px - pos["entry_px"]) / pos["entry_px"] - cost
                trades.append({"entry_date": pos["entry_date"], "exit_date": d["date"].iloc[i],
                               "grade": "TF", "entry_px": pos["entry_px"], "exit_px": exit_px,
                               "ret": ret, "bars_held": i - pos["entry_i"], "reason": reason})
                pos = None
        in_pos[i] = pos is not None
    if pos is not None:
        px = closes[-1]
        trades.append({"entry_date": pos["entry_date"], "exit_date": d["date"].iloc[-1],
                       "grade": "TF", "entry_px": pos["entry_px"], "exit_px": px,
                       "ret": (px - pos["entry_px"]) / pos["entry_px"] - cost,
                       "bars_held": len(d) - pos["entry_i"], "reason": "eod"})
    return {"trades": pd.DataFrame(trades), "annotated": d,
            "in_pos": pd.Series(in_pos, index=d["date"])}


def backtest_daily_trend(self_df: pd.DataFrame, market_df: pd.DataFrame,
                         ma_gate: int = 60, ma_trend: int = 20, donchian: int = 20,
                         er_n: int = 30, er_min: float = 0.30, atr_mult: float = 4.0,
                         vol_mult: float = None, cost: float = 0.0005) -> dict:
    """v2 逻辑的日线版(验证回撤保护, 用含熊市的长历史)。

    进场=大盘闸门(market 日线多头, 前一日)+自身趋势(close>MA_gate)+Donchian突破+ER;
    离场=ATR×atr_mult 移动止损。无未来: bar i-1 评估, i 开盘执行; 闸门用前一日。
    返回 {trades, nav(净值Series), in_mkt(持仓bool)}。
    """
    d = self_df.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    d["ma_gate"] = d["close"].rolling(ma_gate).mean()
    d["atr"] = atr(d, 14)
    d["dc_prev"] = d["high"].shift(1).rolling(donchian).max()
    d["er"] = efficiency_ratio(d["close"], er_n)
    d["self_trend"] = d["close"] > d["ma_gate"]
    # 大盘闸门(market 日线多头), 对齐到 self 日期并取前一日(无未来)
    m = market_df.copy()
    m["date"] = pd.to_datetime(m["date"])
    m["m_gate"] = m["close"].rolling(ma_gate).mean()
    m["m_s"] = m["close"].rolling(ma_trend).mean()
    m["m_up"] = (m["close"] > m["m_gate"]) & (m["m_s"] > m["m_gate"])
    gate = m.set_index("date")["m_up"].fillna(False).reindex(d["date"], fill_value=False)
    d["c_market"] = gate.shift(1, fill_value=False).values
    d["entry_sig"] = d["c_market"] & d["self_trend"] & (d["close"] > d["dc_prev"]) & (d["er"] > er_min)
    if vol_mult is not None:                       # 放量确认
        d["vol_ma"] = d["volume"].rolling(20).mean()
        d["entry_sig"] = d["entry_sig"] & (d["volume"] > vol_mult * d["vol_ma"])

    opens, lows, closes = d["open"].values, d["low"].values, d["close"].values
    atrs, entries = d["atr"].values, d["entry_sig"].values
    trades, pos = [], None
    in_mkt = np.zeros(len(d), dtype=bool)
    for i in range(1, len(d)):
        sig = i - 1
        if pos is None:
            if entries[sig]:
                px = opens[i]
                if np.isfinite(px) and px > 0:
                    pos = {"entry_i": i, "entry_px": px, "entry_date": d["date"].iloc[i], "hh": px}
        else:
            in_mkt[i] = True
            pos["hh"] = max(pos["hh"], closes[i - 1])
            atr_now = atrs[sig] if np.isfinite(atrs[sig]) else pos["entry_px"] * 0.02
            trail = pos["hh"] - atr_mult * atr_now
            if lows[i] <= trail:
                ret = (trail - pos["entry_px"]) / pos["entry_px"] - cost
                trades.append({"entry_date": pos["entry_date"], "exit_date": d["date"].iloc[i],
                               "grade": "D", "entry_px": pos["entry_px"], "exit_px": trail,
                               "ret": ret, "bars_held": i - pos["entry_i"], "reason": "trail"})
                pos = None
    if pos is not None:
        px = closes[-1]
        trades.append({"entry_date": pos["entry_date"], "exit_date": d["date"].iloc[-1],
                       "grade": "D", "entry_px": pos["entry_px"], "exit_px": px,
                       "ret": (px - pos["entry_px"]) / pos["entry_px"] - cost,
                       "bars_held": len(d) - pos["entry_i"], "reason": "eod"})
    # 净值(逐日: 持仓吃当日收益, 空仓为0)
    ret = d["close"].pct_change().fillna(0.0)
    pos_flag = pd.Series(in_mkt, index=d["date"]).shift(1, fill_value=False)   # 前一日持仓决定今日吃收益
    nav = (1 + ret * pos_flag.values).cumprod()
    return {"trades": pd.DataFrame(trades), "nav": nav, "in_mkt": pos_flag, "dates": d["date"],
            "annotated": d, "in_pos": pd.Series(in_mkt, index=d["date"])}


def backtest_crash_guard(index_df: pd.DataFrame, ma_long: int = 200,
                         yield_spread: pd.Series = None) -> dict:
    """纳指"轻择时"防崩: 默认持有, 收盘跌破 MA_long 离场避险, 收复 MA_long 再进。

    设计依据(2000-2026 回测): MA200 趋势破位把纳指回撤 -55.6% 砍到 -26.3%, 年化 12.2%→9.5%;
    收益率曲线倒挂**单独择时失效**(危机爆发时降息致曲线重新变陡), 故只作预警旗不作硬离场。
    yield_spread: 美债10y-2y 利差 Series(按日期索引); 提供时输出倒挂预警 crash_alert。
    无未来: 仓位用前一日状态(shift(1)); 预警用前一日利差。
    """
    d = index_df.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    d["ma_l"] = d["close"].rolling(ma_long).mean()
    above = d["close"] > d["ma_l"]
    in_pos = above.shift(1, fill_value=False).fillna(False)                 # 前一日收盘在MA上 -> 今日持有
    ret = d["close"].pct_change().fillna(0.0)
    nav = (1 + ret * in_pos.values).cumprod()
    d["crash_alert"] = False
    if yield_spread is not None and len(yield_spread):
        sp = yield_spread.reindex(d["date"]).shift(1)      # 前一日利差
        d["crash_alert"] = (sp < 0).fillna(False).values
    return {"nav": nav, "in_pos": pd.Series(in_pos.values, index=d["date"]), "annotated": d}


def _state_from_result(res: dict, atr_mult: float) -> dict:
    """从回测结果提取当前状态(action/trail_stop/...), 60min 与日线通用。"""
    ann, in_pos, trades = res["annotated"], res["in_pos"], res["trades"]
    last = ann.iloc[-1]
    holding = bool(in_pos.iloc[-1])
    entry_sig = bool(last.get("entry_sig", False))
    just_exited = (not trades.empty and trades.iloc[-1]["reason"] != "eod"
                   and pd.Timestamp(trades.iloc[-1]["exit_date"]) == pd.Timestamp(last["date"]))
    action = "持有" if holding else ("刚离场" if just_exited else ("进场" if entry_sig else "观望"))
    trail = None
    if holding:
        # in_pos 以日期为索引, ann 为 RangeIndex: 用 .values 做等长位置布尔掩码, 避免索引错位 AssertionError
        hh = ann.loc[in_pos.values, "close"].max()
        atr_now = last["atr"] if np.isfinite(last.get("atr", np.nan)) else last["close"] * 0.02
        trail = float(hh - atr_mult * atr_now)
    conv = last.get("hard_gate", last.get("self_trend", False))
    return {"action": action, "close": float(last["close"]), "conviction": bool(conv),
            "er": float(last["er"]) if np.isfinite(last.get("er", np.nan)) else None,
            "trail_stop": trail, "as_of": pd.Timestamp(last["date"])}


def _crash_state(res: dict) -> dict:
    """纳指防崩状态: 收盘在 MA_long 上=持有, 跌破=避险; crash_alert=美债曲线倒挂预警。"""
    ann = res["annotated"]
    last = ann.iloc[-1]
    above = bool(last["close"] > last["ma_l"])
    return {"action": "持有" if above else "避险", "close": float(last["close"]),
            "conviction": above, "ma_long": float(last["ma_l"]) if np.isfinite(last["ma_l"]) else None,
            "crash_alert": bool(last.get("crash_alert", False)), "er": None, "trail_stop": None,
            "as_of": pd.Timestamp(last["date"])}


def generate_live_signals(cfg: dict) -> list:
    """实盘组合信号: 读 config.entry_exit.portfolio, 逐标的出信号。

    mode=crash_guard: 纳指轻择时防崩(跌破MA_long避险 + 美债倒挂预警)。
    mode=trend + freq=daily: 日线 v2 趋势。数据来源: 缺省读指数武器库(load_arsenal);
      src=etf 时读 ETF 日线缓存(load_defense, def_<symbol>.parquet, 新浪 fund_etf_hist_sina),
      供红利100 等以 ETF 本身为信号源的防守标的。
    freq=min: 60min v2 趋势。
    """
    from collector.index_min_collector import load_index_min, load_arsenal, load_us_yield, load_defense
    ee = cfg["entry_exit"]
    portfolio = ee.get("portfolio", [])
    if not portfolio:                                   # 兼容旧配置(仅 growth)
        portfolio = [{"symbol": g["index"], "name": g["name"], "etf": g.get("etf", ""),
                      "freq": "min", "mode": "trend", "weight": 0.0, "role": "watch"}
                     for g in ee.get("growth", [])]
    market_min = load_index_min(cfg, ee.get("market"))  # 60min 大盘闸门(给 min 标的)
    us_yield = load_us_yield(cfg)                       # 金融危机因子(美债利差)
    atr_mult = ee.get("atr_trail_mult", 4.0)
    out = []
    for p in portfolio:
        sym, name = p["symbol"], p["name"]
        etf, freq = p.get("etf", ""), p.get("freq", "min")
        weight, role = p.get("weight", 0.0), p.get("role", "")
        mode = p.get("mode", "trend")
        try:
            if mode == "crash_guard":
                df = load_arsenal(cfg, sym)
                if df.empty:
                    raise ValueError("no data")
                res = backtest_crash_guard(df, ma_long=ee.get("crash_ma_long", 200),
                                           yield_spread=us_yield)
                st = _crash_state(res)
            elif freq == "daily":
                # src=etf: 信号源=ETF日线(红利100防守, def_<code>缓存); 缺省=指数武器库
                df = load_defense(cfg, sym) if p.get("src") == "etf" else load_arsenal(cfg, sym)
                if df.empty:
                    raise ValueError("no data")
                res = backtest_daily_trend(df, df, er_min=ee.get("er_min_daily", 0.30),
                                           atr_mult=atr_mult, vol_mult=ee.get("vol_mult_entry"))
                st = _state_from_result(res, atr_mult)
            else:
                df = load_index_min(cfg, sym)
                if df.empty or market_min.empty:
                    raise ValueError("no data")
                res = backtest_trend_follow(df, market_min, cfg)
                st = _state_from_result(res, atr_mult)
            out.append({"board": name, "etf": etf, "weight": weight, "role": role,
                        "freq": freq, "mode": mode, **st})
        except Exception as e:
            log.warning(f"{name}({sym}) 信号生成失败: {e}")
            out.append({"board": name, "etf": etf, "weight": weight, "role": role,
                        "freq": freq, "mode": mode, "action": "无数据", "close": None})
    return out


def signals_to_text(signals: list) -> str:
    """实盘信号转可读文本(CLI/推送用)。"""
    icon = {"进场": "🟢 杀入", "持有": "🔵 持有", "观望": "⚪ 观望", "刚离场": "🔴 刚离场",
            "避险": "🛡️ 避险", "无数据": "⚠️ 无数据"}
    lines = ["📡 组合信号 (纳指轻择时防崩 + 新能源趋势 + 红利100防守 | 突破+ER+放量+ATR移动止损)"]
    alerts = []
    for s in signals:
        w = f" | 配比{s['weight']:.0%}" if s.get("weight") else ""
        head = f"{icon.get(s['action'], s['action'])} {s['board']}({s['etf']}){w}"
        if s["action"] == "无数据":
            lines.append(head + " — 缺数据, 先采集"); continue
        detail = f"收盘 {s['close']:.2f}"
        if s.get("mode") == "crash_guard":
            detail += f" | MA{s.get('ma_long', 0):.0f} {'上方✓' if s['conviction'] else '跌破✗→避险'}"
            if s.get("crash_alert"):
                detail += " | 🚨美债曲线倒挂(衰退预警)"
                alerts.append(s["board"])
        else:
            detail += f" | 趋势{'✓' if s['conviction'] else '✗'}"
            if s["er"] is not None:
                detail += f" | ER {s['er']:.2f}"
            if s["action"] == "持有" and s["trail_stop"]:
                detail += f" | 移动止损 {s['trail_stop']:.2f}(跌破离场)"
            if s["action"] == "进场":
                detail += " | 强势确认, 下根开盘杀入"
        lines.append(f"{head} — {detail} | {s['as_of']:%m-%d}")
    if alerts:
        lines.append(f"\n🚨 金融危机预警: 美债收益率曲线倒挂中(历史每次衰退前均倒挂), 注意 {', '.join(alerts)} 风险敞口。")
    lines.append("\n⚠️ 低频确定性思路; 纳指=轻择时(跌破MA200才避险), 进攻板=严格趋势, 红利100=防守(成长离场时的轮动去处)。非投资建议。")
    return "\n".join(lines)
