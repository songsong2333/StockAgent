"""纳指数据采集层 —— 每日定投 + 趋势交易系统的数据地基。

一切落 `data/nasdaq/`, 与 A 股 ETF 池(data/etf)、周期平台(data/store) 解耦。

采集清单(全部免费公开源, 带硬超时 + 降级):
  ┌ 序列类(日线 OHLCV, → data/nasdaq/idx_<sym>.parquet)
  │   .NDX  纳斯达克100指数      ← 纳指ETF 的跟踪标的(核心)
  │   .IXIC 纳斯达克综合指数     ← 广基参照
  │   NQ    迷你纳指期货(连续)   ← 24h 交易, 是"美股收盘后"的领先信息源
  │   VX    VIX 恐慌指数         ← 市场情绪
  │   CL    WTI 原油期货         ← 通胀/地缘风险
  │   GC    COMEX 黄金           ← 避险温度
  ├ ETF 类(→ data/nasdaq/etf_<code>.parquet)
  │   纳指 ETF 场内日线(新浪源, 稳定不限流)
  ├ 溢价类(→ data/nasdaq/premium.parquet, 长表追加)
  │   QDII ETF 溢价率: 东财折价率优先, 缺失时用"最新净值 × 跟踪指数涨幅"估算 IOPV
  └ 新闻类(→ data/nasdaq/news/<date>.json)
      新浪财经 7x24 全球快讯

⚠️ 诚实原则: 每个采集函数失败都返回空并记 warning, 不抛异常、不编造。
   溢价估算带 nav_stale_days 字段 —— 净值越陈旧, 估算越不可信, 上游必须如实标注。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yaml

from common import setup_logger, ensure_dir, PROJECT_ROOT

log = setup_logger("collector.nasdaq")

# ------------------------------------------------------------------ 序列注册表
# kind: us_index → ak.index_us_stock_sina; future → ak.futures_foreign_hist
#       us_etf   → ak.stock_us_daily(长历史, 用于跨周期的策略验证)
# role: required  → 进因子/策略, 缺失或不健康会直接阻断结论
#       reference → 只做交叉验证/参考, 有问题只记 note 不报警(不污染诊断)
SERIES = {
    "NDX":  {"name": "纳斯达克100",      "kind": "us_index", "symbol": ".NDX",  "role": "required"},
    "IXIC": {"name": "纳斯达克综合",     "kind": "us_index", "symbol": ".IXIC", "role": "required"},
    "QQQ":  {"name": "QQQ(纳指100ETF·美)", "kind": "us_etf", "symbol": "QQQ",  "role": "reference"},
    "NQ":   {"name": "迷你纳指期货",     "kind": "future",   "symbol": "NQ",    "role": "required"},
    "VX":   {"name": "VIX恐慌指数",      "kind": "future",   "symbol": "VX",    "role": "required"},
    "CL":   {"name": "WTI原油期货",      "kind": "future",   "symbol": "CL",    "role": "required"},
    "GC":   {"name": "COMEX黄金",        "kind": "future",   "symbol": "GC",    "role": "reference"},
}


def is_required(sym: str) -> bool:
    return SERIES.get(sym, {}).get("role", "required") == "required"

_STD_COLS = ["date", "open", "high", "low", "close", "volume"]

# ------------------------------------------------------------------ 硬超时调用
# akshare 底层 requests 多数没有 timeout; 东财/集思录偶发挂起会拖死整轮采集。
_EXEC = ThreadPoolExecutor(max_workers=4)


def _call(fn, name: str, timeout: float = 30.0, retries: int = 2, wait: float = 1.5):
    """带硬超时的调用。超时/异常均重试, 最终失败返回 None。"""
    for i in range(retries):
        try:
            return _EXEC.submit(fn).result(timeout=timeout)
        except Exception as e:
            kind = "超时" if "imeout" in type(e).__name__ else type(e).__name__
            log.warning(f"{name} 第{i+1}次失败({kind}): {str(e)[:80]}")
            if i < retries - 1:
                time.sleep(wait)
    return None


# ------------------------------------------------------------------ 路径
def nasdaq_dir(cfg: dict) -> Path:
    d = cfg.get("paths", {}).get("nasdaq_dir", "data/nasdaq")
    p = Path(d)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _series_path(cfg: dict, sym: str) -> Path:
    return nasdaq_dir(cfg) / f"idx_{sym}.parquet"


def _etf_path(cfg: dict, code: str) -> Path:
    return nasdaq_dir(cfg) / f"etf_{str(code).zfill(6)}.parquet"


# ------------------------------------------------------------------ 标的池
def load_pool(cfg: dict) -> dict:
    """读 config/nasdaq_pool.yaml, 代码规范化为 6 位。"""
    p = Path(cfg.get("nasdaq", {}).get("pool_file", "config/nasdaq_pool.yaml"))
    p = p if p.is_absolute() else PROJECT_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"纳指池不存在: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for grp in ("candidates", "alternates"):
        for it in data.get(grp, []) or []:
            it["code"] = str(it["code"]).strip().zfill(6)
    return data


def pool_codes(cfg: dict, include_alt: bool = False) -> List[str]:
    """候选(可选含备选)ETF 代码, 去重保序。"""
    pool = load_pool(cfg)
    codes, seen = [], set()
    groups = ["candidates"] + (["alternates"] if include_alt else [])
    for grp in groups:
        for it in pool.get(grp, []) or []:
            c = str(it["code"]).zfill(6)
            if c not in seen:
                codes.append(c)
                seen.add(c)
    return codes


# ------------------------------------------------------------------ 序列采集
def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if "date" not in df.columns:
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for c in ("open", "high", "low", "close", "volume"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = [c for c in _STD_COLS if c in df.columns]
    if "close" not in keep:
        return pd.DataFrame()
    return df[keep].dropna(subset=["close"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)


def fetch_series(sym: str, timeout: float = 40.0) -> pd.DataFrame:
    """拉单条序列(美股指数 / 外盘期货)。返回标准化 OHLCV。"""
    meta = SERIES.get(sym)
    if not meta:
        log.warning(f"未知序列 {sym}")
        return pd.DataFrame()
    import akshare as ak
    if meta["kind"] == "us_index":
        raw = _call(lambda: ak.index_us_stock_sina(symbol=meta["symbol"]),
                    f"{sym}({meta['name']})", timeout=timeout)
    elif meta["kind"] == "us_etf":
        raw = _call(lambda: ak.stock_us_daily(symbol=meta["symbol"]),
                    f"{sym}({meta['name']})", timeout=timeout)
    else:
        raw = _call(lambda: ak.futures_foreign_hist(symbol=meta["symbol"]),
                    f"{sym}({meta['name']})", timeout=timeout)
    if raw is None:
        return pd.DataFrame()
    return _normalize_ohlcv(raw)


def update_series(cfg: dict, syms: Optional[List[str]] = None) -> Tuple[int, List[str]]:
    """增量更新序列(全量拉取后合并去重 —— 源一次返回完整历史, 简单可靠)。"""
    syms = syms or list(SERIES.keys())
    d = ensure_dir(nasdaq_dir(cfg))
    ok, failed = 0, []
    for sym in syms:
        try:
            new = fetch_series(sym)
            if new.empty:
                failed.append(sym)
                continue
            path = d / f"idx_{sym}.parquet"
            old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
            comb = pd.concat([old, new], ignore_index=True) if not old.empty else new
            comb = comb.sort_values("date").drop_duplicates("date").reset_index(drop=True)
            comb.to_parquet(path, index=False)
            ok += 1
        except Exception as e:
            log.warning(f"{sym} 更新异常: {e}")
            failed.append(sym)
        time.sleep(cfg.get("collector", {}).get("request_sleep", 0.8))
    log.info(f"纳指序列采集: {ok}/{len(syms)} 成功, 失败 {failed}")
    return ok, failed


def load_series(cfg: dict, sym: str) -> pd.DataFrame:
    """读序列。不存在返回空 DataFrame。"""
    path = _series_path(cfg, sym)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


# ------------------------------------------------------------------ ETF 日线
def fetch_etf_daily(code: str, timeout: float = 30.0) -> pd.DataFrame:
    """纳指 ETF 场内日线(新浪 fund_etf_hist_sina, 稳定不限流, 历史 6 年+)。

    东财 fund_etf_hist_em 在本机频繁断连, 故与项目其它模块保持一致走新浪。
    """
    import akshare as ak
    code = str(code).strip().zfill(6)
    prefix = "sh" if code.startswith("5") else "sz"
    raw = _call(lambda: ak.fund_etf_hist_sina(symbol=f"{prefix}{code}"),
                f"{code}(纳指ETF日线)", timeout=timeout)
    if raw is None:
        return pd.DataFrame()
    df = raw.rename(columns={"day": "date"}) if "day" in raw.columns else raw.copy()
    return _normalize_ohlcv(df)


def update_etf_daily(cfg: dict, codes: Optional[List[str]] = None) -> Tuple[int, List[str]]:
    """增量更新纳指 ETF 日线。"""
    codes = codes or pool_codes(cfg)
    d = ensure_dir(nasdaq_dir(cfg))
    ok, failed = 0, []
    for code in codes:
        try:
            new = fetch_etf_daily(code)
            if new.empty:
                failed.append(code)
                continue
            path = d / f"etf_{code}.parquet"
            old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
            comb = pd.concat([old, new], ignore_index=True) if not old.empty else new
            comb = comb.sort_values("date").drop_duplicates("date").reset_index(drop=True)
            comb.to_parquet(path, index=False)
            ok += 1
        except Exception as e:
            log.warning(f"{code} ETF日线更新异常: {e}")
            failed.append(code)
        time.sleep(cfg.get("collector", {}).get("request_sleep", 0.8))
    log.info(f"纳指ETF日线采集: {ok}/{len(codes)} 成功, 失败 {failed}")
    return ok, failed


def load_etf_daily(cfg: dict, code: str) -> pd.DataFrame:
    path = _etf_path(cfg, code)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


# ------------------------------------------------------------------ ETF 溢价
def _parse_em_nav_row(row: pd.Series) -> Tuple[Optional[float], Optional[float], Optional[str], Optional[float]]:
    """从东财 fund_etf_fund_daily_em 一行解析 (市价, 单位净值, 净值日期, 官方折价率)。

    净值列名形如 '2026-10-08-单位净值', 值可能是 '---'(T 日未出)。取日期最新的有效值。
    """
    price, official = None, None
    try:
        price = float(pd.to_numeric(row.get("市价"), errors="coerce"))
    except Exception:
        price = None
    try:
        v = pd.to_numeric(row.get("折价率"), errors="coerce")
        official = None if pd.isna(v) else float(v) / 100.0
    except Exception:
        official = None
    best_date, best_nav = None, None
    for col in row.index:
        if not str(col).endswith("-单位净值"):
            continue
        ds = str(col)[: -len("-单位净值")]
        try:
            d = pd.Timestamp(ds)
        except Exception:
            continue
        try:
            v = pd.to_numeric(row[col], errors="coerce")
        except Exception:
            continue
        if pd.isna(v):
            continue
        if best_date is None or d > best_date:
            best_date, best_nav = d, float(v)
    return price, best_nav, (best_date.strftime("%Y-%m-%d") if best_date is not None else None), official


def fetch_etf_premium(cfg: dict, codes: Optional[List[str]] = None,
                      timeout: float = 60.0) -> pd.DataFrame:
    """抓取纳指 ETF 溢价快照。

    返回 columns: [date, code, name, price, nav, nav_date, nav_stale_days,
                   official_rate, premium, premium_src]

    premium 口径(诚实标注):
      - src='em_official': 东财直接给的折价率(最可信, 但 QDII T 日净值常缺 → 常为空)
      - src='estimated'  : 自算 —— 最新净值 × (1 + 跟踪指数自净值日起涨幅) = 估算 IOPV,
                           premium = 市价/估算IOPV - 1。nav_stale_days 越大越不可信。
    自算是常态(QDII 净值滞后 1~2 个交易日), 因此上游必须读 nav_stale_days 决定措辞权重。
    """
    import akshare as ak
    codes = codes or pool_codes(cfg)
    pool = load_pool(cfg)
    name_of = {str(it["code"]).zfill(6): it.get("name", "")
               for grp in ("candidates", "alternates") for it in pool.get(grp, []) or []}

    raw = _call(lambda: ak.fund_etf_fund_daily_em(), "东财ETF净值/折价率", timeout=timeout, retries=2)
    idx = load_series(cfg, "NDX")
    idx_last = pd.Timestamp(idx["date"].max()) if not idx.empty else None
    today = pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))

    rows = []
    if raw is not None and not raw.empty:
        raw = raw.copy()
        raw["基金代码"] = raw["基金代码"].astype(str).str.zfill(6)
        sel = raw[raw["基金代码"].isin(codes)]
        for _, r in sel.iterrows():
            code = str(r["基金代码"]).zfill(6)
            price, nav, nav_date, official = _parse_em_nav_row(r)
            premium, src, stale = None, None, None
            if price and nav and nav_date:
                nav_ts = pd.Timestamp(nav_date)
                stale = int((today - nav_ts).days)
                if official is not None:
                    premium, src = official, "em_official"
                else:
                    iopv = _estimate_iopv(nav, nav_ts, idx)
                    if iopv and iopv > 0:
                        premium, src = price / iopv - 1.0, "estimated"
            rows.append({"date": today, "code": code,
                         "name": name_of.get(code, str(r.get("基金简称", ""))),
                         "price": price, "nav": nav, "nav_date": nav_date,
                         "nav_stale_days": stale,
                         "official_rate": official, "premium": premium,
                         "premium_src": src,
                         "nav_asof_index": str(idx_last.date()) if idx_last is not None else None})
    else:
        log.warning("东财净值接口失败, 溢价本次无数据(计入降级说明)")
    return pd.DataFrame(rows)


def _estimate_iopv(nav: float, nav_date: pd.Timestamp, idx: pd.DataFrame) -> Optional[float]:
    """估算 IOPV = 净值 × (1 + 跟踪指数自净值日起的累计涨幅)。

    净值日 = 该净值对应的美股收盘日; 指数取 nav_date 之后(含当日对齐)到最新可得的累计涨幅。
    """
    if idx is None or idx.empty:
        return None
    d = idx.copy()
    d["date"] = pd.to_datetime(d["date"])
    base = d[d["date"] <= nav_date]
    if base.empty:
        return None
    base_close = float(base.iloc[-1]["close"])
    last_close = float(d.iloc[-1]["close"])
    if base_close <= 0:
        return None
    return nav * (last_close / base_close)


# ------------------------------------------------------- 净值日期口径（实测认定）
# 天天基金 pingzhongdata 的日期标签比【真实估值日】早 1 天。证据（两条互相独立）:
#   · 东财公布的净值日期 2026-09-30 的净值 2.0409, 恰好落在天天基金标签 2026-09-29 上
#     —— 原审计样本的全部标的逐值吻合（scripts/audit_nav_alignment.py 的检验0 可复跑复核）
#   · 该序列周末行占 19.2% ≈ 1/5; 真实估值日只在工作日, 标签整体 -1 天正好把
#     周一~周五映射成周日~周四 → 周末占 1/5。这正是"标签偏移"的指纹。
# 修正标签后, corr(nav_ret_V, 美股同日场次收益) = +0.61（n≈2400）,
# 而未修正时最高相关会出现在"标签 D+1"那一档 —— 那不是领先, 是标签偏移。
NAV_LABEL_OFFSET_DEFAULT = 1


def nav_true_dates(nav: pd.Series, offset: Optional[int] = None) -> pd.Series:
    """把净值序列的标签平移 offset 天 → 索引变成【真实估值日】。

    不做这一步, 后面每一个"净值日"判断都会整体错一天。
    """
    if nav is None or nav.empty:
        return nav
    off = NAV_LABEL_OFFSET_DEFAULT if offset is None else int(offset)
    out = nav.copy()
    out.index = pd.DatetimeIndex(out.index) + pd.Timedelta(days=off)
    return out.sort_index()


def detect_nav_label_offset(nav: pd.Series, official_date, official_nav: float,
                            tol: float = 1e-4) -> Optional[int]:
    """用官方(净值日期, 净值)在序列里逐值匹配, 反解标签偏移天数。

    返回 int(官方日期 − 匹配到的标签); 找不到返回 None。
    逐值恒等匹配比"比相关性"靠得住得多 —— 它不依赖两个市场的日历对齐。
    """
    if nav is None or nav.empty or official_date is None or official_nav is None:
        return None
    hits = nav.index[(nav - float(official_nav)).abs() < tol]
    if len(hits) == 0:
        return None
    return int((pd.Timestamp(official_date) - pd.Timestamp(hits[-1])).days)


def asof_align(idx, series: pd.Series, lag: int = 0, tol_days: int = 8) -> pd.Series:
    """把 series 按日历对齐到 idx: 取「series 的日期 ≤ idx − lag」的最后一根。

    用 merge_asof 实现, 天然处理两边日历不同(周末/中美假日都不同)。
    lag=0 → 同日或之前最近的; lag=1 → 要求至少早一天。
    """
    if series is None or len(series) == 0:
        return pd.Series(index=pd.DatetimeIndex(idx), dtype=float)
    u = pd.DataFrame({"a_date": pd.to_datetime(idx)}).sort_values("a_date")
    r = pd.DataFrame({"date": pd.DatetimeIndex(series.index), "v": series.values}).sort_values("date")
    r["key"] = r["date"] + pd.Timedelta(days=int(lag))
    m = pd.merge_asof(u, r[["key", "v"]], left_on="a_date", right_on="key",
                      direction="backward", tolerance=pd.Timedelta(days=tol_days))
    return pd.Series(m["v"].values, index=pd.DatetimeIndex(m["a_date"].values))


def update_premium(cfg: dict, codes: Optional[List[str]] = None) -> bool:
    """抓溢价快照并追加到 data/nasdaq/premium.parquet(按 date+code 去重, 保留最新)。"""
    df = fetch_etf_premium(cfg, codes)
    if df.empty:
        log.warning("溢价快照为空, 跳过写入")
        return False
    path = nasdaq_dir(cfg) / "premium.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    comb = pd.concat([old, df], ignore_index=True) if not old.empty else df
    comb["date"] = pd.to_datetime(comb["date"])
    comb = (comb.sort_values("date")
                .drop_duplicates(subset=["date", "code"], keep="last")
                .reset_index(drop=True))
    ensure_dir(nasdaq_dir(cfg))
    comb.to_parquet(path, index=False)
    log.info(f"溢价快照写入: {len(df)} 只, 累计 {len(comb)} 行")
    return True


def load_premium(cfg: dict, code: Optional[str] = None, days: int = 60) -> pd.DataFrame:
    """读溢价历史(可按 code 过滤, 取最近 days 天)。

    数据来源两份, 合并后以实盘快照(premium.parquet)优先:
      · premium.parquet       —— 每日实盘快照, 权威但只有最近几天
      · premium_hist.parquet  —— backfill_premium 回填的历史, 提供 IC 与分位所需的长样本
    没有历史这两样,"溢价处于历史多少分位"和溢价 IC 都无从谈起。
    """
    frames = []
    for name in ("premium_hist.parquet", "premium.parquet"):
        p = nasdaq_dir(cfg) / name
        if p.exists():
            try:
                frames.append(pd.read_parquet(p))
            except Exception as e:
                log.debug(f"{name} 读取失败: {e}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].astype(str).str.zfill(6)
    # 实盘快照排在后面 → keep="last" 让它覆盖同日同码的回填值
    df = df.drop_duplicates(subset=["date", "code"], keep="last")
    if code:
        df = df[df["code"] == str(code).zfill(6)]
    if days:
        cutoff = df["date"].max() - pd.Timedelta(days=days)
        df = df[df["date"] >= cutoff]
    return df.sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ 溢价历史回填
def fetch_nav_history(code: str, timeout: int = 30, retries: int = 2) -> pd.Series:
    """拉某只基金的全量单位净值历史(天天基金 pingzhongdata)。

    为什么用这个源: f10/lsjz 接口单页被限在 20 条, 3226 条要 162 次请求;
    pingzhongdata/<code>.js 一次返回全部历史(实测 513100 共 3226 条, 2013-04 至今)。
    返回 Series: index=A股日期, value=单位净值。
    """
    import re
    url = f"https://fund.eastmoney.com/pingzhongdata/{code}.js"
    hdr = {"Referer": "https://fund.eastmoney.com/", "User-Agent": "Mozilla/5.0"}
    txt = _call(lambda: requests.get(url, headers=hdr, timeout=timeout).text,
                f"nav_hist({code})", timeout=timeout, retries=retries)
    if not txt:
        return pd.Series(dtype=float)
    m = re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", txt, re.S)
    if not m:
        log.warning(f"{code} 净值历史未匹配到 Data_netWorthTrend")
        return pd.Series(dtype=float)
    try:
        arr = json.loads(m.group(1))
    except Exception as e:
        log.warning(f"{code} 净值 JSON 解析失败: {e}")
        return pd.Series(dtype=float)
    pts = {}
    for x in arr:
        try:
            y = float(x["y"])
        except Exception:
            continue                              # 停牌/未披露的占位值
        if y > 0:
            pts[pd.Timestamp(int(x["x"]), unit="ms").normalize()] = y
    s = pd.Series(pts).sort_index()
    return s[~s.index.duplicated(keep="last")]


def backfill_premium(cfg: dict, codes: Optional[List[str]] = None, save: bool = True) -> dict:
    """回填纳指 ETF 溢价历史 → data/nasdaq/premium_hist.parquet。

    【口径 —— 这里有一个必须做对的选择】
    QDII 净值公布有滞后, 所以 A股 T 日收盘时【看不到 nav(T)】。若直接用
    close(T)/nav(T)-1 当历史因子值, 就是未来函数(与 NQ 那次同一个错误)。

    ⚠️ 且必须先把净值标签修正为【真实估值日】(见 NAV_LABEL_OFFSET_DEFAULT)——
    天天基金的标签比真估值日早一天。历史版本这里用的是 nav.shift(1) +
    (1+ndx_ret(T-1)) 推平: 那等于拿【真估值日 T 的净值】(比当时可得的多了一整个
    美股 session) 再乘一个上一日涨幅, 等价于把两个 session 的指数收益注进了
    "溢价"里 —— 溢价因子被污染成了短期指数反转信号。

    修正后: 决策时点真正可得的只有
        nav(真估值日 ≤ T-2)   —— 已公布(公布滞后 1~2 天)
        r_us(美股场次 ≤ T-1)  —— 收在北京 T 日 05:00, 早于 A股收盘
    于是把最近可得的净值沿最后一个已收盘 session 推平到 T-1:
        est_premium(T) = close(T) / ( nav(V ≤ T-2) × (1 + r_us(≤T-1)) ) - 1
    这与盘中实时层 fair_value 的口径【同源】(那边是 nav(V) × NDX(最新已收盘)/NDX(V))。

    实测(C 513100, 2014→2026, n≈2400): 该估计器中位偏差 ≈ 0, MAE ≈ 1.4pp。
    1.4pp 的噪声对"成本闸门"用途够用(阈值 3%/6%), 不足以支撑日频择时 —— 也会体现在 IC 上。
    """
    from strategy.nasdaq_factors import SERIES_LAG, _align
    pool = load_pool(cfg)
    code_list = codes or pool_codes(cfg)
    if save and not set(pool_codes(cfg)).issubset(set(code_list)):
        raise ValueError("save=True 必须回填全部主池，禁止子集覆盖持仓历史")
    name_of = {it["code"]: it.get("name", it["code"]) for it in (pool.get("candidates") or [])}
    ndx = load_series(cfg, "NDX")
    if ndx.empty:
        return {"ok": False, "error": "NDX 序列缺失, 先跑 update_all"}
    ndx = ndx.copy()
    ndx["date"] = pd.to_datetime(ndx["date"])
    ndx = ndx.sort_values("date").reset_index(drop=True)
    ndx["r"] = ndx["close"].pct_change()

    rows, stats = [], {}
    for code in code_list:
        nav_raw = fetch_nav_history(code)
        if nav_raw.empty or len(nav_raw) < 60:
            stats[code] = {"ok": False, "reason": "净值历史不足或接口失败"}
            continue
        nav = nav_true_dates(nav_raw)              # 标签 → 真实估值日
        etf = load_etf_daily(cfg, code)
        if etf.empty:
            stats[code] = {"ok": False, "reason": "ETF 日线缺失"}
            continue
        e = etf.copy()
        e["date"] = pd.to_datetime(e["date"])
        px = e.set_index("date")["close"].sort_index()
        px = px[~px.index.duplicated(keep="last")]

        d = pd.DataFrame({"px": px}).dropna()
        d = d[d["px"] > 0]
        # 净值: 取「真估值日 ≤ T-2」(公布滞后) —— 用日历对齐, 不用行位移
        # (行位移会落到周末/假日行上, 历史版本正是踩了这个)
        d["nav"] = asof_align(d.index, nav, lag=2, tol_days=25)
        d["nav_date"] = asof_align(d.index,
                                   pd.Series(nav.index, index=nav.index),
                                   lag=2, tol_days=25)
        # r_us(美股场次 ≤ T-1) 对齐到 A股日期: 美股日期整体后移 SERIES_LAG 天
        ndx_r = pd.Series(ndx["r"].values, index=pd.to_datetime(ndx["date"]))
        growth = _align(pd.DataFrame({"date": ndx_r.index, "r": ndx_r.values}),
                        pd.DatetimeIndex(d.index), SERIES_LAG.get("NDX", 1), col="r")
        d = d.join(growth.rename("g")).dropna()
        d = d[(d["nav"] > 0) & (1.0 + d["g"]) > 0]
        est = d["px"] / (d["nav"] * (1.0 + d["g"])) - 1.0
        est = est.replace([np.inf, -np.inf], np.nan).dropna()
        est = est[est.abs() < 1.0]                # 明显错误的点(拆分/分红导致)剔除
        if est.empty:
            stats[code] = {"ok": False, "reason": "对齐后无有效样本"}
            continue
        sel = d.reindex(est.index)
        rows.append(pd.DataFrame({
            "date": est.index, "code": code, "name": name_of.get(code, code),
            "price": sel["px"].values,
            "nav": sel["nav"].values,
            "nav_date": [pd.Timestamp(x).strftime("%Y-%m-%d") if pd.notna(x) else None
                         for x in sel["nav_date"].values],
            "nav_stale_days": [(pd.Timestamp(i) - pd.Timestamp(x)).days if pd.notna(x) else None
                               for i, x in zip(est.index, sel["nav_date"].values)],
            "official_rate": None, "premium": est.values,
            "premium_src": "backfill_est",
            "nav_asof_index": [pd.Timestamp(i).strftime("%Y-%m-%d") for i in est.index],
        }))
        stats[code] = {"ok": True, "n": int(len(est)), "start": str(est.index.min().date()),
                       "end": str(est.index.max().date()),
                       "median": round(float(est.median()), 5)}

    if not rows:
        return {"ok": False, "error": "无可回填数据", "stats": stats}
    out = pd.concat(rows, ignore_index=True).sort_values(["date", "code"])
    if save:
        if any(not stats.get(c, {}).get("ok") for c in code_list):
            return {"ok": False, "error": "全量回填未完成，保留原历史", "stats": stats}
        path = nasdaq_dir(cfg) / "premium_hist.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            out = pd.concat([old[~old["code"].isin(code_list)], out], ignore_index=True)
        out.to_parquet(path, index=False)
        log.info(f"溢价历史回填: {len(out)} 行 / {len(rows)} 只 → {path.name}")
    return {"ok": True, "rows": int(len(out)), "codes": len(rows), "stats": stats}


def premium_percentile(cfg: dict, code: str, value: Optional[float] = None,
                       window: Optional[int] = None) -> Optional[float]:
    """某只 ETF 当前溢价在自身历史中的分位(0~1)。历史不足返回 None。

    ⚠️ window=None 时用【全历史】—— 这里有一个必须知道的坑:
       2014-2023 溢价几乎不存在(中位 0.4%), 2025-2026 却有 50~70% 的交易日 >5%。
       全历史分位被"旧时代"主导, 于是 9.8% 这种当前 regime 的**常态**会被算成 99 分位,
       恒久显示"极度罕见"。做决策请优先用 premium_regime() 的近期分位。
       本函数的全历史口径保留, 仅用于回答"这在十几年里有多罕见"。
    """
    hist = load_premium(cfg, code=code, days=0)
    if hist.empty:
        return None
    hist = hist.sort_values("date")
    s = pd.to_numeric(hist["premium"], errors="coerce").dropna()
    if window:
        s = s.tail(int(window))
    if len(s) < 60:
        return None
    v = float(s.iloc[-1] if value is None else value)
    return round(float((s <= v).mean()), 4)


# 当前 regime 的自适应窗口(交易日)。60 个交易日 ≈ 3 个月。
#   · 太长(250) 会被"溢价几乎不存在"的旧时代拖住, 锚点滞后 → 目标价永远够不到市价;
#   · 太短(20)  在溢价快速抬升初期 anchor 会被拉得过高, 失去"等相对便宜"的意义。
# 实测(513110, 2026-10): W=60 → 目标价距现价 −1.9%(可成交); W=250 → −5.8%(约等于不成交)。
PREMIUM_REGIME_WINDOW_DEFAULT = 60


def premium_regime(cfg: dict, code: str, window: Optional[int] = None,
                   premium: Optional[float] = None,
                   asof: Optional[str] = None) -> Optional[dict]:
    """把"当前溢价贵不贵"翻译成【相对自身近期分布】的判断 —— 本项目的定投总闸。

    为什么必须放弃绝对阈值(3%/6%):
        那套阈值是在"溢价几乎不存在"的 2014-2023 校准的。到 2026 年,
        58% 的交易日溢价 >5%, 连续 5 个月稳定在 6.5%~9%, 并用一个月走到 11.7%。
        用旧阈值去卡现在的价格 → premium_factor 恒为 0 → 定投一次都买不进,
        系统表现为"每天跑、每天算、永远不下单"。锚必须跟着 regime 走。

    口径(严格只用【已完成】的交易日, asof 当日及以后一律剔除):
        anchor = 近 window 日溢价的【中位数】 —— 当前 regime 的事实溢价水平
        sigma  = 同窗口标准差
        z      = (premium - anchor) / sigma   ← 唯一用于"买不买/买多少"的量
        pctile = 该溢价在【近 window 日】中的分位(不是全历史)
    """
    hist = load_premium(cfg, code=code, days=0)
    if hist.empty or "premium" not in hist.columns:
        return None
    d = hist.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["premium"] = pd.to_numeric(d["premium"], errors="coerce")
    d = d.dropna(subset=["date", "premium"])
    if asof is not None:
        d = d[d["date"] < pd.Timestamp(asof)]
    d = d.sort_values("date").drop_duplicates("date", keep="last")
    w = int(window or PREMIUM_REGIME_WINDOW_DEFAULT)
    d = d.tail(w)
    s = d["premium"]
    if len(s) < 20:
        return None
    anchor = float(s.median())
    sigma = float(s.std())
    cur = float(s.iloc[-1]) if premium is None else float(premium)
    z = None if (not np.isfinite(sigma) or sigma <= 1e-9) else float((cur - anchor) / sigma)
    return {
        "anchor": round(anchor, 5), "sigma": round(sigma, 5),
        "z": None if z is None else round(z, 3),
        "pctile": round(float((s <= cur).mean()), 4),
        "level": round(cur, 5),
        "n": int(len(s)), "window": int(len(s)),
        "span": [str(d["date"].min().date()), str(d["date"].max().date())],
    }


# ------------------------------------------------------------------ 全球快讯
# 关键词 → 对纳指的方向权重(粗筛, 精细打分交给 agent/GLM 或 news 因子的打分函数)
NEWS_KEYWORDS = {
    "bull": ["降息", "鸽派", "反弹", "上涨", "创新高", "超预期", "AI", "人工智能", "英伟达",
             "算力", "芯片", "半导体", "宽松", "达成协议", "缓和", "停火", "回购"],
    "bear": ["加息", "鹰派", "暴跌", "下跌", "衰退", "通胀超预期", "制裁", "关税", "冲突",
             "战争", "违约", "债务上限", "抛售", "裁员", "泡沫", "监管", "反垄断"],
}


def fetch_global_news(timeout: float = 30.0, limit: int = 20) -> pd.DataFrame:
    """新浪财经 7x24 全球快讯。返回 columns: [time, content]。"""
    import akshare as ak
    raw = _call(lambda: ak.stock_info_global_sina(), "新浪全球快讯", timeout=timeout, retries=2)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["time", "content"])
    df = raw.rename(columns={"时间": "time", "内容": "content"})
    df["time"] = df["time"].astype(str)
    return df.head(limit).reset_index(drop=True)


def score_news(df: pd.DataFrame) -> dict:
    """关键词粗筛打分(轻量、可离线复现)。返回 {n, bull, bear, score, hits_top}。

    score ∈ [-1, 1], 只在标题/正文命中关键词时偏离 0 —— 这是【粗筛】, 不是语义理解。
    语义级判断由 agent(可选 GLM)负责, 本函数保证无网络/无 key 时系统依然可跑。
    """
    if df is None or df.empty:
        return {"n": 0, "bull": 0, "bear": 0, "score": 0.0, "hits_top": []}
    bull = bear = 0
    hits = []
    for _, r in df.iterrows():
        txt = str(r.get("content", ""))
        b = sum(1 for k in NEWS_KEYWORDS["bull"] if k in txt)
        s = sum(1 for k in NEWS_KEYWORDS["bear"] if k in txt)
        bull += b
        bear += s
        if b != s:
            hits.append({"dir": "bull" if b > s else "bear", "text": txt[:60]})
    total = bull + bear
    score = 0.0 if total == 0 else (bull - bear) / total
    return {"n": int(len(df)), "bull": bull, "bear": bear,
            "score": round(float(score), 3), "hits_top": hits[:5]}


def update_news(cfg: dict) -> dict:
    """抓快讯 → 打分 → 落盘(快照 json + 每日情绪 parquet)。返回打分结果。"""
    df = fetch_global_news()
    res = score_news(df)
    d = ensure_dir(nasdaq_dir(cfg) / "news")
    today = datetime.now().strftime("%Y-%m-%d")
    if not df.empty:
        (d / f"{today}.json").write_text(
            json.dumps({"date": today, "scored": res, "items": df.to_dict("records")},
                       ensure_ascii=False, indent=1), encoding="utf-8")
    path = nasdaq_dir(cfg) / "news_sentiment.parquet"
    row = pd.DataFrame([{"date": pd.Timestamp(today), **{k: res[k] for k in ("n", "bull", "bear", "score")}}])
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    comb = pd.concat([old, row], ignore_index=True) if not old.empty else row
    comb["date"] = pd.to_datetime(comb["date"])
    comb = comb.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    comb.to_parquet(path, index=False)
    log.info(f"快讯 {res['n']} 条, 情绪分 {res['score']:+.2f} (多{res['bull']}/空{res['bear']})")
    return res


def load_news_sentiment(cfg: dict) -> pd.DataFrame:
    path = nasdaq_dir(cfg) / "news_sentiment.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ 数据体检
def data_quality(cfg: dict) -> dict:
    """序列体检: 缺口 / 陈旧 / 行数。返回 {ok, issues:[...], notes:[...], series:{...}}。

    issues 只收「必需序列」的问题 —— 它们会直接污染信号或回测结论。
    notes 收「参考序列」的问题, 只记录不拦截: 例如 stock_us_daily('QQQ') 实测缺
    2005-2010 共 6 年。一个看不见的数据洞比算错的公式更危险(它看起来完全正常),
    所以照旧体检并打印, 但不让参考序列的问题把整轮诊断拽成"数据不可信"。
    主力长周期口径已改用 IXIC, 不再依赖 QQQ。
    """
    from datetime import date as _date
    today = pd.Timestamp(_date.today())
    issues, notes, info = [], [], {}
    for sym in SERIES:
        df = load_series(cfg, sym)
        if df.empty:
            info[sym] = {"rows": 0, "status": "missing"}
            (issues if is_required(sym) else notes).append(
                f"{sym}({SERIES[sym]['name']}) 完全缺失 → 先跑采集")
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        yrs = d.groupby(d["date"].dt.year).size()
        span = range(int(yrs.index[0]), int(yrs.index[-1]) + 1)
        holes = [int(y) for y in span if y not in yrs.index]
        thin = [int(y) for y, n in yrs.items() if n < 60]
        last = pd.Timestamp(d["date"].max())
        stale = int((today - last).days)
        info[sym] = {"rows": int(len(d)), "start": str(d["date"].min().date()),
                     "end": str(last.date()), "stale_days": stale,
                     "holes": holes, "thin_years": thin,
                     "role": SERIES[sym].get("role", "required")}
        # 判定: 中间整年缺失 = 严重(会污染长周期回测); 长期未更新 = 严重(信号会过期)
        mid_holes = [y for y in holes if yrs.index[0] < y < yrs.index[-1]]
        req = is_required(sym)
        bucket = issues if req else notes
        if mid_holes:
            bucket.append(f"{sym}({SERIES[sym]['name']}) 中间缺整年 {mid_holes} → "
                          + ("长周期回测不可信" if req else "参考用, 已弃用为回测口径"))
        if stale > 10:
            info[sym]["status"] = "stale"
            bucket.append(f"{sym}({SERIES[sym]['name']}) 已 {stale} 天未更新 → 信号可能过期")
        elif mid_holes:
            info[sym]["status"] = "holed"
        else:
            info[sym]["status"] = "ok"
    return {"ok": len(issues) == 0, "issues": issues, "notes": notes, "series": info}


# ------------------------------------------------------------------ 总入口
def update_all(cfg: dict, include_alt: bool = False) -> dict:
    """收盘后全量更新。返回 {ok, failed, notes}。任一子项失败不阻断其余。"""
    notes: List[str] = []
    result = {"ok": [], "failed": [], "notes": notes}

    ok, failed = update_series(cfg)
    result["ok"].append(f"序列 {ok}条")
    if failed:
        result["failed"] += failed
        notes.append(f"序列失败: {','.join(failed)}(用缓存)")

    ok2, failed2 = update_etf_daily(cfg, pool_codes(cfg, include_alt))
    result["ok"].append(f"ETF日线 {ok2}只")
    if failed2:
        result["failed"] += failed2
        notes.append(f"ETF日线失败: {','.join(failed2)}(用缓存)")

    try:
        if not update_premium(cfg):
            notes.append("溢价快照为空(东财净值接口不可用)")
    except Exception as e:
        notes.append(f"溢价采集异常: {str(e)[:40]}")

    try:
        res = update_news(cfg)
        if res.get("n", 0) == 0:
            notes.append("全球快讯为空")
    except Exception as e:
        notes.append(f"快讯采集异常: {str(e)[:40]}")

    log.info(f"纳指数据更新完成: {result['ok']}; 降级: {notes}")
    return result


if __name__ == "__main__":
    from common import load_config
    cfg = load_config()
    print(json.dumps(update_all(cfg), ensure_ascii=False, indent=2))
