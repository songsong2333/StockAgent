"""纳指因子引擎 —— 注册表式设计, 一处定义、处处复用。

【为什么是注册表】
用户要的是一个"不断迭代变强"的系统, 而不是一锤子买卖。迭代的前提是:
  新增/替换一个因子 = 加一个函数 + 在注册表写一行 + 在 config 里给个权重。
不需要动策略、复盘、回测、推送任何一行代码。`nasdaq_agent` 挖掘出新因子后,
只要它产出同构的 (raw, score) 序列, 就能立即进入 IC 跟踪与回测验证。

【因子契约】
每个因子函数签名: `fn(ctx) -> pd.DataFrame`, 索引 = A股交易日, 至少两列:
    raw_<name>  原始值(人看得懂的量, 如溢价率 0.021)
    <name>      方向分 ∈ [-1, 1], 【正 = 看多纳指】
可得性: 早期数据缺失时填 NaN, 不做任何插值/回填 —— 缺数据就是缺数据。

【时序诚实 —— 本模块最容易出错的地方, 故显式声明, 并附实测证据】
决策时点 = A股 T 日收盘(15:00 北京)。可用信息的上界:
  · 美股现货指数(.NDX/.IXIC) 与 ETF(QQQ): 用 US 日期 <= T-1 的收盘
    (T-1 日收盘发生在 T 日北京 04:00, 早于 A股 T 日收盘)。
  · 外盘期货(NQ/VX/CL/GC): 同样只能用 US 日期 <= T-1 的收盘 —— 这里曾有一个
    反直觉但必须遵守的结论, 见下。

【为什么期货也必须退到 T-1 —— 一次实证纠错】
最初的直觉是"期货 24h 交易, 所以 A股 T 日收盘时能看到期货 T 日的 bar", 于是给
NQ/VX/CL/GC 设了 lag=0。这是错的, 而且错得很贵。实测证据(交易日数据):

  · corr(NQ_ret_t, NDX_ret_t) = +0.953 —— 期货日线 bar 与现货日线 bar 标的是
    同一场美股交易(都收在 T+1 北京 05:00)。所以 T 日 bar 在 A股 T 日收盘时【还没生成】。
  · 用 lag=0 时: "NQ 昨日涨幅" 对 A股纳指ETF 未来5日收益的 RankIC = +0.297
    (n=2033, 前后半段 +0.304/+0.289, 看起来"极其稳健")。
    但把未来收益里 T→T+1 那一天【剔除】后: RankIC = -0.036。
    同期 NDX 给出完全一样的 +0.305 / -0.026。
  · 结论: 这 0.30 的 IC 全部来自"A股 ETF 次日补涨美股 T 日行情"这个机械缺口 ——
    因子偷看了 T 日美股行情, 而 ETF 要到 T+1 才反映。NQ 相对 NDX 在【日线口径上
    没有任何信息增量】(+0.30 vs +0.30 完全相同)。

所以: SERIES_LAG 全部为 1。要拿到"期货盘高于现货"那点真实增量, 唯一诚实的做法是
在决策时点抓一条【期货实时快照】(盘中报价, 只含 T 日 06:00→15:00 欧洲盘那段),
即 data/nasdaq/realtime.parquet。该文件不存在时, 系统一律按 lag=1 工作,
实盘与回测口径完全一致 —— 宁可少赚, 不可虚高。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from common import setup_logger

log = setup_logger("strategy.nasdaq_factors")

# 各序列相对 A股决策日的"可得滞后"(天)。
# 恒为 1: 所有外盘序列(含期货)的 T 日 bar 都收在 T+1 北京 05:00, A股 T 日收盘时尚未生成。
# 唯一能合法打破该约束的是 realtime.parquet(盘中快照), 由 load_ctx 单独叠加并显式标注。
SERIES_LAG = {"NDX": 1, "IXIC": 1, "QQQ": 1, "NQ": 1, "VX": 1, "CL": 1, "GC": 1}

# 允许被实时快照覆盖的序列: 只有 24h 连续交易的品种才有盘中价可言
REALTIME_OK = ("NQ", "VX", "CL", "GC")

EPS = 1e-12


# ==================================================================== 上下文
@dataclass
class NasdaqCtx:
    """因子计算的共享上下文: 一次加载, 多因子复用。"""
    cfg: dict
    strict: bool = False                       # True=回测/IC(不引入当日期货 bar)
    a_dates: pd.DatetimeIndex = None           # A股交易日序列
    us: Dict[str, pd.Series] = field(default_factory=dict)   # 对齐到 A股日期的序列收盘
    etf: Dict[str, pd.DataFrame] = field(default_factory=dict)
    premium: pd.DataFrame = field(default_factory=pd.DataFrame)
    news: pd.DataFrame = field(default_factory=pd.DataFrame)
    asof: Optional[pd.Timestamp] = None
    notes: List[str] = field(default_factory=list)


def _align(us_df: pd.DataFrame, a_dates: pd.DatetimeIndex, lag_days: int,
           col: str = "close") -> pd.Series:
    """把美股序列对齐到 A股交易日: 取 us.date <= T - lag_days 的最后一根。

    用 merge_asof(把 us 的日期整体后移 lag_days 作为 key)实现, 天然处理两边不同的节假日。
    """
    if us_df is None or us_df.empty:
        return pd.Series(index=a_dates, dtype=float)
    u = us_df[["date", col]].copy()
    u["date"] = pd.to_datetime(u["date"])
    u = u.dropna(subset=[col]).sort_values("date")
    if lag_days:
        u["key"] = u["date"] + pd.Timedelta(days=int(lag_days))
    else:
        u["key"] = u["date"]
    left = pd.DataFrame({"a_date": pd.to_datetime(a_dates)}).sort_values("a_date")
    m = pd.merge_asof(left, u[["key", col]], left_on="a_date", right_on="key",
                      direction="backward")
    m.index = pd.DatetimeIndex(m["a_date"])
    return m[col]


def _cum_ret_aligned(us_df: pd.DataFrame, a_dates, lag_days: int, n: int) -> pd.Series:
    """先在美国序列上算 n 日收益, 再对齐到 A股日期(避免跨假日的错位)。"""
    if us_df is None or us_df.empty:
        return pd.Series(index=a_dates, dtype=float)
    d = us_df[["date", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    d["r"] = d["close"].pct_change(n)
    return _align(d, a_dates, lag_days, col="r")


def _a_share_dates(cfg: dict) -> pd.DatetimeIndex:
    """A股交易日: 优先用纳指 ETF 日线并集, 退化到沪深300 指数日线。"""
    from collector.nasdaq_collector import pool_codes, load_etf_daily, nasdaq_dir
    dates = []
    for code in pool_codes(cfg):
        df = load_etf_daily(cfg, code)
        if not df.empty:
            dates.append(pd.to_datetime(df["date"]))
            break
    if not dates:
        p = nasdaq_dir(cfg).parent / "index_daily" / "sh000300.parquet"
        if p.exists():
            dates.append(pd.to_datetime(pd.read_parquet(p)["date"]))
    if not dates:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(sorted(set(dates[0].dt.normalize())))


def load_realtime(cfg: dict) -> pd.DataFrame:
    """读实时期货快照(盘中价)。columns: [date, sym, price]。不存在则返回空表。

    这张表是"期货比现货多走一段"这件事唯一合法的落地形式: 它必须是在
    A股 T 日收盘【之前/同时】抓到的报价。任何"用 T 日收盘 bar 冒充实时"的做法
    都会引入未来函数(见模块 docstring 的实测证据)。
    """
    from collector.nasdaq_collector import nasdaq_dir
    p = nasdaq_dir(cfg) / "realtime.parquet"
    if not p.exists():
        return pd.DataFrame()
    try:
        d = pd.read_parquet(p)
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        return d
    except Exception as e:
        log.debug(f"realtime.parquet 读取失败: {e}")
        return pd.DataFrame()


def load_ctx(cfg: dict, strict: bool = False) -> NasdaqCtx:
    """加载全部原始数据并对齐到 A股交易日。

    strict 的作用已收窄: 它【不再】改变历史序列的滞后口径(恒为 SERIES_LAG=1),
    只控制"是否允许叠加 realtime.parquet 实时快照"。
    · strict=True  → 完全不看实时快照(回测/IC 评估/任何要算历史收益的场合)
    · strict=False → 若存在 realtime.parquet 则叠加, 并在 notes 里声明叠加了什么
    由于该文件当前不存在, 两种模式结果一致 —— 实盘与回测同一把尺子。
    """
    from collector.nasdaq_collector import (load_series, load_etf_daily, load_premium,
                                            load_news_sentiment, pool_codes, SERIES)
    a_dates = _a_share_dates(cfg)
    ctx = NasdaqCtx(cfg=cfg, strict=strict, a_dates=a_dates)
    if len(a_dates) == 0:
        ctx.notes.append("无 A股交易日序列(纳指ETF日线未采集)")
        return ctx

    for sym in SERIES:
        df = load_series(cfg, sym)
        if df.empty:
            ctx.notes.append(f"序列 {sym} 缺失")
            continue
        ctx.us[sym] = _align(df, a_dates, SERIES_LAG.get(sym, 1))

    # 实时快照叠加(仅实盘且文件存在)。用【最新一根 A股日期】上只覆盖当日值,
    # 历史行不动 —— 否则等于给历史回填未来数据。
    if not strict:
        rt = load_realtime(cfg)
        if not rt.empty and len(a_dates):
            last_day = a_dates.max()
            applied = []
            for sym in REALTIME_OK:
                if sym not in ctx.us:
                    continue
                v = rt[(rt["date"] == last_day) & (rt["sym"] == sym)]["price"]
                if len(v):
                    ctx.us[sym].loc[last_day] = float(v.iloc[-1])
                    applied.append(sym)
            if applied:
                ctx.notes.append(f"已叠加实时快照({last_day.date()}): {', '.join(applied)}")

    for code in pool_codes(cfg):
        df = load_etf_daily(cfg, code)
        if not df.empty:
            ctx.etf[code] = df

    ctx.premium = _safe(load_premium, cfg, days=0)
    ctx.news = _safe(load_news_sentiment, cfg)
    ctx.asof = pd.Timestamp(a_dates.max())
    return ctx


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception as e:      # 缺文件/空表都走这里, 不阻断
        log.debug(f"可选数据加载失败: {e}")
        return pd.DataFrame()


def _tanh(x, scale=1.0):
    x = np.asarray(x, dtype=float)
    return np.tanh(np.nan_to_num(x, nan=0.0) / (scale + EPS))


def _zscore_roll(s: pd.Series, win: int = 60) -> pd.Series:
    m = s.rolling(win, min_periods=max(10, win // 3)).mean()
    sd = s.rolling(win, min_periods=max(10, win // 3)).std()
    return (s - m) / sd.replace(0, np.nan)


# ==================================================================== 因子实现
def f_ndx_mom(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """纳指自身动量: 昨日涨幅(用户点名) + 周/月动量。

    正 = 看多。历史上纳指短周期动量与中期动量的最优混合比例会漂移,
    由滚动 IC(config.nasdaq.iterate)持续校准 —— 这里给的是可解释的起点。
    """
    from collector.nasdaq_collector import load_series
    raw = load_series(ctx.cfg, "NDX")
    dates = ctx.a_dates
    r1 = _cum_ret_aligned(raw, dates, 1, 1)
    r5 = _cum_ret_aligned(raw, dates, 1, 5)
    r20 = _cum_ret_aligned(raw, dates, 1, 20)
    score = 0.5 * _tanh(r1, 0.015) + 0.3 * _tanh(r5, 0.040) + 0.2 * _tanh(r20, 0.080)
    return pd.DataFrame({"raw_ndx_ret1": r1, "raw_ndx_ret5": r5, "raw_ndx_ret20": r20,
                         "ndx_mom": pd.Series(score, index=dates)})


def f_nq_lead(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """迷你纳指期货 vs 纳指现货的日线差分(期货领先的【诚实现金流版本】)。

    【这个因子被降级了, 原因写在这里以免后人再踩】
    最初的设计是"期货 24h 交易 → A股 T 日收盘时已能看到期货 T 日 bar", 于是把 NQ 设为
    lag=0, 并把它当成"信息增量最大的因子"给了 0.20 权重。实测证伪:
      · 期货日线 bar 与现货日线 bar 是同一场美股交易(corr=+0.953), lag=0 即偷看 T 日美股;
      · 该口径下 RankIC 高达 +0.297, 但剔除"A股 ETF 次日补涨"那一天的收益后只剩 -0.036;
      · 同样的 +0.30 用 NDX 现货就能拿到, 所以 NQ 在日线口径上【没有信息增量】。
    留下的这个版本只做诚实的差分(两边都在 T-1), 实测 h=20 RankIC 约 0.00, 属于噪声,
    因此在 config 里权重为 0 —— 注册它只是为了让它继续进 IC 表被跟踪, 一旦接入
    realtime.parquet(盘中快照)它才有被重新赋权的资格。
    """
    from collector.nasdaq_collector import load_series
    dates = ctx.a_dates
    empty = pd.DataFrame({"raw_nq_lead": pd.Series(index=dates, dtype=float),
                          "raw_nq_ret1": pd.Series(index=dates, dtype=float),
                          "nq_lead": pd.Series(index=dates, dtype=float)})
    nq, ndx = load_series(ctx.cfg, "NQ"), load_series(ctx.cfg, "NDX")
    if nq.empty or ndx.empty:
        return empty
    # 两边统一用 SERIES_LAG(=1) 对齐; 不用 ctx.strict 改变口径, 否则回测与实盘不同尺
    r_nq = _cum_ret_aligned(nq, dates, SERIES_LAG.get("NQ", 1), 1)
    r_ndx = _cum_ret_aligned(ndx, dates, SERIES_LAG.get("NDX", 1), 1)
    lead = r_nq - r_ndx
    # 差分本身量纲很小(通常 ±2%), 用 1% 作 tanh 尺度; 再叠加一个弱的 NQ 自身动量项
    score = 0.75 * _tanh(lead, 0.010) + 0.25 * _tanh(r_nq, 0.012)
    return pd.DataFrame({"raw_nq_lead": lead, "raw_nq_ret1": r_nq,
                         "nq_lead": pd.Series(score, index=dates)})


def f_premium(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """ETF 溢价 —— 成本因子, 不是情绪因子。

    对 A股 QDII 投资者, 高溢价 = 开局先亏。溢价 5% 意味着纳指要涨 5% 才回本。
    故 score 在溢价为正时迅速转负, 折价时给正分(便宜)。

    数据滞后的诚实处理: QDII 净值 T+1/T+2 才出, 所以盘中看到的溢价都是【估算】。
    估算 = 最新净值 × (1 + 纳指自净值日起涨幅)。nav_stale_days 越大, 估算越飘,
    这里按 stale 天数给一个可信度折扣 (`conf`), 让老数据自动闭嘴。
    """
    dates = ctx.a_dates
    pm = ctx.premium
    if pm is None or pm.empty:
        return pd.DataFrame({"raw_premium": pd.Series(index=dates, dtype=float),
                             "premium": pd.Series(index=dates, dtype=float)})
    pm = pm.copy()
    pm["date"] = pd.to_datetime(pm["date"]).dt.normalize()
    # 全池均值(等权): 池内多只跟踪同一指数, 均值即"这个市场当前的溢价水位"
    g = pm.dropna(subset=["premium"]).groupby("date")["premium"].mean()
    lvl = g.reindex(dates).ffill(limit=3)         # 允许最多顺延3天(纳指ETF并非每天都有快照)
    chg5 = lvl.diff(5)
    conf = pd.Series(1.0, index=dates)
    if "nav_stale_days" in pm.columns:
        st = pm.groupby("date")["nav_stale_days"].mean().reindex(dates).ffill(limit=3)
        conf = (1.0 - (st.fillna(0).clip(0, 6) / 6.0) * 0.7).clip(0.3, 1.0)   # 陈旧6天→可信度0.3
    score = (-0.75 * _tanh(lvl, 0.020) - 0.25 * _tanh(chg5, 0.010)) * conf
    return pd.DataFrame({"raw_premium": lvl, "raw_premium_chg5": chg5,
                         "premium_conf": conf,
                         "premium": pd.Series(np.asarray(score), index=dates)})


def f_news(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """国际热点新闻情绪(新浪 7x24 全球快讯的关键词粗筛)。

    这是【粗筛】不是语义理解: 命中"降息/英伟达/AI"记多, "关税/衰退/制裁"记空。
    语义级判断留给 agent(GLM 可选), 以保证无 key / 断网时系统仍可运行。
    历史只有从本系统上线那天开始累积 —— 之前的日期一律 NaN(不伪造)。
    """
    dates = ctx.a_dates
    nw = ctx.news
    if nw is None or nw.empty:
        return pd.DataFrame({"raw_news": pd.Series(index=dates, dtype=float),
                             "news": pd.Series(index=dates, dtype=float)})
    nw = nw.copy()
    nw["date"] = pd.to_datetime(nw["date"]).dt.normalize()
    s = nw.set_index("date")["score"].reindex(dates)
    return pd.DataFrame({"raw_news": s, "news": s.clip(-1, 1)})


def f_oil(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """原油期货。

    机制假设(可被 IC 证伪): 油价急涨 → 通胀预期抬升 → 加息/紧缩预期 → 压制高估值成长股(纳指)。
    故给负号。若滚动 IC 长期证伪, 迭代 agent 会把权重压到 0 —— 这正是它存在的意义。
    """
    from collector.nasdaq_collector import load_series
    raw = load_series(ctx.cfg, "CL")
    dates = ctx.a_dates
    lag = SERIES_LAG.get("CL", 1)
    r1 = _cum_ret_aligned(raw, dates, lag, 1)
    r5 = _cum_ret_aligned(raw, dates, lag, 5)
    score = -(0.35 * _tanh(r1, 0.030) + 0.65 * _tanh(r5, 0.055))
    return pd.DataFrame({"raw_oil_ret1": r1, "raw_oil_ret5": r5,
                         "oil": pd.Series(score, index=dates)})


def f_vix(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """市场情绪: VIX 恐慌指数。

    两个维度: ①相对自身近60日的水平(z) ②单日跳升(急升=恐慌事件)。
    高分位/急升 → 对趋势不利(负); 低位平静 → 正。注意: 对"定投"而言高 VIX 反而是加仓窗口,
    故定投侧不用本因子的符号, 而走 dca_oversold(ctx 的另一路)。
    """
    from collector.nasdaq_collector import load_series
    raw = load_series(ctx.cfg, "VX")
    dates = ctx.a_dates
    lag = SERIES_LAG.get("VX", 1)
    v = _align(raw, dates, lag, "close")
    z = _zscore_roll(v, 60)
    chg1 = v.diff(1) / v.shift(1).replace(0, np.nan)
    score = -0.6 * np.clip(np.nan_to_num(z, nan=0.0), -1, 1) - 0.4 * _tanh(chg1, 0.15)
    return pd.DataFrame({"raw_vix": v, "raw_vix_chg1": chg1,
                         "vix": pd.Series(score, index=dates)})


def f_crowding(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """市场拥挤度: 场内资金往这个赛道里挤的程度。

    代理量(全部来自可得数据):
      · vol_ratio: ETF 成交额 / 近20日均值 → 突然放量 = 情绪涌入
      · ETF 份额变化(场内新增) 仅东财有, 缺失则不参与
      · 溢价本身的水平(高频数据里已单列, 这里只取"溢价为正且持续"的部分)
    拥挤 = 未来的卖出压力, 故给负分。
    """
    dates = ctx.a_dates
    ratios = []
    for df in ctx.etf.values():
        if "amount" not in df.columns and "volume" not in df.columns:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        col = "amount" if "amount" in d.columns else "volume"
        s = d.set_index("date")[col].astype(float)
        s = s[~s.index.duplicated(keep="last")]
        base = s.rolling(20, min_periods=10).mean()
        ratios.append((s / base.replace(0, np.nan)).reindex(dates))
    if not ratios:
        return pd.DataFrame({"raw_vol_ratio": pd.Series(index=dates, dtype=float),
                             "crowding": pd.Series(index=dates, dtype=float)})
    vol_ratio = pd.concat(ratios, axis=1).mean(axis=1)
    prem = None
    if ctx.premium is not None and not ctx.premium.empty:
        pm = ctx.premium.copy()
        pm["date"] = pd.to_datetime(pm["date"]).dt.normalize()
        prem = pm.dropna(subset=["premium"]).groupby("date")["premium"].mean().reindex(dates).ffill(limit=3)
    prem_pos = (prem.fillna(0).clip(lower=0) / 0.03).clip(0, 1) if prem is not None else pd.Series(0.0, index=dates)
    score = -(0.6 * np.clip((vol_ratio.fillna(1) - 1.5) / 1.5, 0, 1) + 0.4 * prem_pos)
    return pd.DataFrame({"raw_vol_ratio": vol_ratio, "raw_premium_pos": prem_pos,
                         "crowding": pd.Series(score, index=dates)})


def f_yield(ctx: NasdaqCtx, **_) -> pd.DataFrame:
    """美债: 曲线倒挂(衰退预警) + 长端利率快速上行(估值杀)。

    复用已有 data/index_daily/us_yield_spread.parquet(东财 bond_zh_us_rate)。
    """
    from common import PROJECT_ROOT
    dates = ctx.a_dates
    p = PROJECT_ROOT / "data" / "index_daily" / "us_yield_spread.parquet"
    empty = pd.DataFrame({"raw_yield_spread": pd.Series(index=dates, dtype=float),
                          "yield": pd.Series(index=dates, dtype=float)})
    if not p.exists():
        return empty
    try:
        d = pd.read_parquet(p)
    except Exception:
        return empty
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    # 美债序列同样是"美国交易日"标签(收在 T-1 北京凌晨), 一律退到 T-1
    lag = 1
    sp = _align(d, dates, lag, "us_10y2y")
    y10 = _align(d, dates, lag, "us_10y")
    d10 = y10.diff(20)
    score = 0.5 * _tanh(sp, 0.75) - 0.5 * _tanh(d10, 0.50)
    return pd.DataFrame({"raw_yield_spread": sp, "raw_us10y_chg20": d10,
                         "yield": pd.Series(score, index=dates)})


# ==================================================================== 注册表
FACTORS: Dict[str, dict] = {
    "ndx_mom":  {"fn": f_ndx_mom,  "label": "纳指动量",   "desc": "纳指昨日/周/月涨幅(用户点名)"},
    "nq_lead":  {"fn": f_nq_lead,  "label": "纳指期货领先", "desc": "迷你纳指期货(24h)已走、现货未反映的一段"},
    "premium":  {"fn": f_premium,  "label": "ETF溢价",    "desc": "QDII溢价水平与变化(成本/拥挤)"},
    "news":     {"fn": f_news,     "label": "国际快讯",   "desc": "全球热点新闻关键词情绪(粗筛)"},
    "oil":      {"fn": f_oil,      "label": "原油期货",   "desc": "WTI 涨幅 → 通胀预期 → 压制成长"},
    "vix":      {"fn": f_vix,      "label": "市场情绪",   "desc": "VIX 水平分位 + 单日跳升"},
    "crowding": {"fn": f_crowding, "label": "市场拥挤度", "desc": "ETF 成交额异动 + 溢价为正的持续度"},
    "yield":    {"fn": f_yield,    "label": "美债利率",   "desc": "10y-2y 倒挂 + 长端上行斜率"},
}

# 定投侧不用的因子(方向分与成本/拥挤高度重叠, 避免对定投重复惩罚)
DCA_EXCLUDE = ("premium", "crowding")


def weights(cfg: dict) -> Dict[str, float]:
    """从 config 读因子权重(nasdaq.factors.w_<name>)。"""
    fc = cfg.get("nasdaq", {}).get("factors", {}) or {}
    out = {}
    for name in FACTORS:
        w = fc.get(f"w_{name}", 0.0)
        try:
            out[name] = float(w)
        except Exception:
            out[name] = 0.0
    return out


# ==================================================================== 面板
def build_factor_panel(cfg: dict, strict: bool = True) -> pd.DataFrame:
    """因子面板: 索引=A股交易日, 列为 raw_* 与各因子方向分, 外加组合分。"""
    ctx = load_ctx(cfg, strict=strict)
    if len(ctx.a_dates) == 0:
        return pd.DataFrame()
    parts = {}
    for name, meta in FACTORS.items():
        try:
            df = meta["fn"](ctx)
        except Exception as e:
            log.warning(f"因子 {name} 计算失败: {e}")
            continue
        if df is None or df.empty:
            continue
        df = df.reindex(ctx.a_dates)
        parts[name] = df
    if not parts:
        return pd.DataFrame(index=ctx.a_dates)

    raw_cols, score_cols = {}, {}
    for name, df in parts.items():
        for c in df.columns:
            if c.startswith("raw_"):
                raw_cols[c] = df[c]
            elif c == name:
                score_cols[name] = df[c]
            else:
                raw_cols[c] = df[c]
    panel = pd.DataFrame({**raw_cols, **score_cols}, index=ctx.a_dates)

    w = weights(cfg)
    panel = _apply_weights(panel, w)
    panel.attrs["notes"] = ctx.notes
    panel.attrs["strict"] = strict
    return panel


def _apply_weights(panel: pd.DataFrame, w: Dict[str, float]) -> pd.DataFrame:
    """把各因子方向分按权重合成 `score`(方向分, 供趋势用) 与 `score_dca`(供定投用)。

    缺失因子: 按 0 分处理(中性), 并把该因子的权重从分母里剔除 —— 即"不因为没数据就拉偏结论"。
    """
    names = [n for n in FACTORS if n in panel.columns]
    if not names:
        return panel
    W = pd.Series({n: w.get(n, 0.0) for n in names}, dtype=float)
    num = pd.Series(0.0, index=panel.index)
    den = pd.Series(0.0, index=panel.index)
    num_dca = pd.Series(0.0, index=panel.index)
    den_dca = pd.Series(0.0, index=panel.index)
    for n in names:
        s = pd.to_numeric(panel[n], errors="coerce")
        avail = s.notna()
        num = num.add((s.fillna(0.0) * W[n]).where(avail, 0.0), fill_value=0.0)
        den = den.add(pd.Series(W[n], index=panel.index).where(avail, 0.0), fill_value=0.0)
        if n not in DCA_EXCLUDE:
            num_dca = num_dca.add((s.fillna(0.0) * W[n]).where(avail, 0.0), fill_value=0.0)
            den_dca = den_dca.add(pd.Series(W[n], index=panel.index).where(avail, 0.0), fill_value=0.0)
    panel["score"] = (num / den.replace(0, np.nan)).clip(-1, 1)
    panel["score_dca"] = (num_dca / den_dca.replace(0, np.nan)).clip(-1, 1)
    panel["score_wsum"] = den
    panel.attrs["weights"] = w
    return panel


def latest_snapshot(cfg: dict, strict: bool = False) -> dict:
    """最新一期快照(实盘用)。返回每个因子的 raw/score 与综合分, 供简报逐条举例。"""
    panel = build_factor_panel(cfg, strict=strict)
    if panel.empty:
        return {"ok": False, "error": "因子面板为空(数据未采集)", "factors": {}}
    valid = panel[panel["score_dca"].notna() | panel["score"].notna()]
    row = (valid if not valid.empty else panel).iloc[-1]
    factors = {}
    for name, meta in FACTORS.items():
        if name not in panel.columns:
            continue
        s = row.get(name)
        factors[name] = {
            "label": meta["label"], "desc": meta["desc"],
            "score": None if pd.isna(s) else round(float(s), 3),
            "raw": {c.replace("raw_", ""): (None if pd.isna(row[c]) else round(float(row[c]), 5))
                    for c in panel.columns if c.startswith("raw_") and _belongs(name, c)},
        }
    return {
        "ok": True,
        "asof": pd.Timestamp(panel.index[-1]).strftime("%Y-%m-%d"),
        "score": None if pd.isna(row.get("score")) else round(float(row["score"]), 3),
        "score_dca": None if pd.isna(row.get("score_dca")) else round(float(row["score_dca"]), 3),
        "weights": panel.attrs.get("weights", {}),
        "factors": factors,
        "notes": panel.attrs.get("notes", []),
    }


_RAW_PREFIX = {
    "ndx_mom": ("ndx_",), "nq_lead": ("nq_",), "premium": ("premium",),
    "news": ("news",), "oil": ("oil_",), "vix": ("vix",),
    "crowding": ("vol_ratio", "premium_pos"), "yield": ("yield_", "us10y_"),
}


def _belongs(name: str, col: str) -> bool:
    c = col.replace("raw_", "")
    return c.startswith(_RAW_PREFIX.get(name, (name,)))
