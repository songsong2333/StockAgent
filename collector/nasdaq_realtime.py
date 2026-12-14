"""纳指 ETF 盘中实时快照 —— 半小时级执行价的数据地基。

为什么必须有这一层(而不是继续用日线)
--------------------------------------------------------------------
日线只能支撑"今天该不该买"。要做到"现在挂什么价、买多少股", 决策要在
A 股盘中每个时点重做一次, 而盘中唯一会变的量有三个:

  1. ETF 场内现价        —— 决定溢价, 也决定你的限价单挂在哪
  2. 估算公平净值(IOPV)   —— 盘中【固定】: nav(D) × NDX(最新收盘)/NDX(D)
  3. 外盘期指盘中动向     —— 唯一会动的领先信息(见下)

关于 (2) 的口径认定(实测, 不是推断)
--------------------------------------------------------------------
结论: 公布净值 nav(真估值日 V) 反映的正是【同日 V】的纳指收盘。
  净值日 V 的净值, 是在北京 V+1 日凌晨美股收盘后算出来的 —— 所以 A 股 T 日盘中
  可得的净值是 nav(V ≤ T-1)(或假期前的最近估值日), 它已经包含了最后一个
  美股收盘日的信息。若两者日期不同(如 A 股长假), 用 `_estimate_iopv` 把净值
  沿 NDX 涨幅推平到最新 —— 这与既有日线口径【完全同源】。

⚠️ 这条结论曾被自己推翻过一次, 值得记下来(详见 scripts/audit_nav_alignment.py):
  天天基金 pingzhongdata 的【日期标签比真估值日早一天】。当时直接拿"标签 D"
  去对"美股 D", 得到 corr ≈ +0.05(≈0), 于是误判"同日假设是错的", 改成
  "nav(D) 反映美股 D-1"(在未修正的坐标系里 corr=+0.463, 看起来证据很足)。
  真相是标签偏移。两条独立证据:
    · 东财公布的净值日期 2026-09-30 的净值, 恰好落在天天基金标签 2026-09-29 上
      —— 7/7 只标的逐值吻合
    · 该序列周末行占 19.2% ≈ 1/5(真实估值日只在工作日; 标签整体 -1 天正好把
      周一~周五映射成周日~周四, 周末占 1/5)
  修正标签后, corr(nav_ret_V, 美股同日场次) = +0.61(n≈2400), 同日那一档最高。
  **教训: 不要用一个数据源的日期标签去否定另一个数据源; 要用官方字段做锚,
  并且做逐值恒等匹配, 而不是比相关性。**

关于 (3) 的合法形态(这是本项目最贵的一个坑的正确解法)
--------------------------------------------------------------------
早期版本的 nq_lead 因子曾拿到 RankIC +0.297, 后被证伪: NQ 的日线 bar 与
NDX 现货是【同一场美股交易】(corr=+0.953), 所以"A 股收盘时能看到 T 日 NQ bar"
这个前提是错的 —— 那是未来函数(实测剔除"A股ETF次日补涨美股T日行情"那一天后
IC 只剩 -0.036, 同样的 +0.30 用 NDX 现货也能拿到 → NQ 零增量)。

真正合法的用法是【盘中】: A 股 T 日 13:00 时, NQ 从"美股 T-1 收盘"至今已经走了
一段(亚洲/欧洲时段)。这一段是【已经发生、且尚未被 A 股 ETF 定价】的真实增量,
且在决策时点可观测。本模块的 `intraday_lead` 就是它。

⚠️ 但必须诚实标注: 这个量【没有历史】(需要逐 tick 快照才能回填), 因此禁止直接
给因子权重。先由本模块以只读方式每天累积, 待样本 ≥60 个交易日后再用 IC 校验。
接口设计成"只提供数字 + 不自动进 score", 就是为了防止再犯一次"用没有样本的
因子做决策"的错。

数据源
--------------------------------------------------------------------
· ETF/指数: 新浪 hq.sinajs.cn (轻量、不限流、实测代理与否都通)
· 外盘期指: 同上, hf_NQ / hf_ES / hf_VX / hf_CL / hf_GC (24h, 盘中持续更新)
· 净值基准: 东财基金档案(当日缓存一次, 见 load_nav_basis)
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from common import setup_logger

log = setup_logger("collector.nasdaq_realtime")

SINA_HQ = "https://hq.sinajs.cn/list={codes}"
SINA_HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
}
SINA_TIMEOUT = 12.0

# 外盘期指代码 → 中文名(名称也从接口读, 这里只作为解析失败时的兜底)
FUTURES = {
    "NQ": "纳斯达克指数期货", "ES": "标普500指数期货", "YM": "道琼斯指数期货",
    "VX": "VIX恐慌指数期货", "CL": "纽约原油", "GC": "纽约黄金",
}

_EXEC = ThreadPoolExecutor(max_workers=4)


def _f(x) -> Optional[float]:
    """宽容转 float; 空串/None/非数字 → None。"""
    try:
        v = float(x)
        return None if pd.isna(v) else v
    except Exception:
        return None


def quote_freshness(row, *, today=None, now=None, fresh_after="10:30") -> dict:
    """唯一新鲜度判定：日期、成交证据、时间窗；价格等于前收仅留作证据。"""
    clock = pd.Timestamp(now or datetime.now())
    day = str(pd.Timestamp(today or clock).date())
    date = row.get("quote_date", row.get("date"))
    volume = _f(row.get("volume"))
    evidence = {"quote_date": date, "quote_time": row.get("quote_time", row.get("time")),
                "today": day, "now": str(clock), "fresh_after": fresh_after,
                "volume": volume, "price": _f(row.get("price")),
                "prev_close": _f(row.get("prev_close"))}
    evidence["price_equals_prev_close"] = (evidence["price"] is not None and
                                            evidence["price"] == evidence["prev_close"])
    if str(date) != day:
        state, reason = "stale_quote_date", "行情日期非当日或缺失，报价未更新"
    elif volume is None or volume <= 0:
        state, reason = "stale_no_trade", "当日无成交证据，现价不用于决策"
    elif clock.time() < datetime.strptime(fresh_after, "%H:%M").time():
        state, reason = "stale_premarket", f"{fresh_after} 前仅提供盘前情报，不做 ETF 决策"
    else:
        state, reason = "fresh", "当日报价有成交且已过 ETF 决策起点"
    return {"state": state, "reason": reason, "evidence": evidence}


# ------------------------------------------------------------------ 底层抓取
def _fetch_hq(symbols: List[str], timeout: float = SINA_TIMEOUT) -> List[str]:
    """抓新浪 hq 原始行。失败抛异常(调用方决定降级)。"""
    url = SINA_HQ.format(codes=",".join(symbols))
    r = requests.get(url, headers=SINA_HEADERS, timeout=timeout)
    r.raise_for_status()
    # 新浪返回 GBK, 但名称字段只有少数非 ASCII; 用 gbk 解不出时回退 utf-8
    try:
        text = r.content.decode("gbk")
    except Exception:
        text = r.text
    return [ln.strip() for ln in text.strip().split("\n") if ln.strip()]


def _hq_field(line: str) -> Tuple[str, List[str]]:
    """把 'var hq_str_sh513100="a,b,c";' 拆成 (代码, 字段列表)。"""
    m = re.match(r'var hq_str_([A-Za-z0-9_]+)="(.*)";?\s*$', line)
    if not m:
        return "", []
    return m.group(1), m.group(2).split(",")


# ------------------------------------------------------------------ 解析
def parse_etf_line(line: str) -> Optional[dict]:
    """解析 A 股场内基金/ETF 的一行。

    字段口径(A 股通用, 实测 513100 校验: 成交量×价 ≈ 成交额 ✓):
      [0]名称 [1]今开 [2]昨收 [3]现价 [4]最高 [5]最低 [6]买一价 [7]卖一价
      [8]成交量(股) [9]成交额(元) ... [30]日期 [31]时间
    停牌/未开盘时现价为 0 → 整体视为无效(返回 None), 避免拿去算溢价。
    """
    code, f = _hq_field(line)
    if not code or len(f) < 10:
        return None
    price = _f(f[3])
    prev = _f(f[2])
    if not price or price <= 0:
        return None
    return {
        "symbol": code,
        "code": code[-6:],
        "name": f[0],
        "open": _f(f[1]), "prev_close": prev, "price": price,
        "high": _f(f[4]), "low": _f(f[5]),
        "bid": _f(f[6]), "ask": _f(f[7]),
        "volume": _f(f[8]), "amount": _f(f[9]),
        "date": f[30] if len(f) > 30 else "",
        "time": f[31] if len(f) > 31 else "",
        "pct": round(price / prev - 1.0, 6) if prev else None,
    }


def parse_futures_line(line: str) -> Optional[dict]:
    """解析新浪外盘期指一行(15 字段)。

    实测字段(以 hf_NQ 校验):
      [0]现价 [1]空 [2]买价 [3]卖价 [4]最高 [5]最低 [6]时间
      [7]昨收 [8]开盘 [9]持仓 [12]日期 [13]名称
    高低价做一致性护栏: 若 high < price 或 low > price(说明字段顺序与预期不符),
    置 None 而不是把脏数据当行情用。
    """
    sym, f = _hq_field(line)
    if not sym or not sym.startswith("hf_") or len(f) < 14:
        return None
    key = sym[3:]
    price = _f(f[0])
    if not price or price <= 0:
        return None
    high, low = _f(f[4]), _f(f[5])
    if high is not None and high < price:
        high = None
    if low is not None and low > price:
        low = None
    prev = _f(f[7])
    return {
        "sym": key, "name": f[13] or FUTURES.get(key, key),
        "price": price, "bid": _f(f[2]), "ask": _f(f[3]),
        "high": high, "low": low, "prev_close": prev, "open": _f(f[8]),
        "open_interest": _f(f[9]),
        "date": f[12] if len(f) > 12 else "", "time": f[6] if len(f) > 6 else "",
        "pct": round(price / prev - 1.0, 6) if prev else None,
    }


# ------------------------------------------------------------------ 对外抓取
def sh_sz(code: str) -> str:
    """6 位代码 → 新浪前缀代码(5/6 开头=沪, 其余=深)。"""
    c = str(code).zfill(6)
    return ("sh" if c[0] in "56" else "sz") + c


def fetch_etf_realtime(codes: List[str], timeout: float = SINA_TIMEOUT) -> pd.DataFrame:
    """批量抓 ETF 实时行情。返回 DataFrame, 空表示全部失败(调用方降级)。"""
    if not codes:
        return pd.DataFrame()
    syms = [sh_sz(c) for c in codes]
    lines = _fetch_hq(syms, timeout=timeout)
    rows = [r for r in (parse_etf_line(ln) for ln in lines) if r]
    missing = set(syms) - {r["symbol"] for r in rows}
    if missing:
        log.warning(f"ETF 实时行情缺失(停牌或代码无效): {','.join(sorted(missing))}")
    return pd.DataFrame(rows)


def fetch_futures_realtime(syms: Optional[List[str]] = None,
                           timeout: float = SINA_TIMEOUT) -> pd.DataFrame:
    """批量抓外盘期指实时。"""
    syms = syms or list(FUTURES)
    lines = _fetch_hq([f"hf_{s}" for s in syms], timeout=timeout)
    rows = [r for r in (parse_futures_line(ln) for ln in lines) if r]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 净值基准(当日缓存)
def _nav_basis_path(cfg: dict) -> Path:
    from collector.nasdaq_collector import nasdaq_dir
    return nasdaq_dir(cfg) / "nav_basis.json"


def fetch_nav_basis(cfg: dict, codes: Optional[List[str]] = None) -> Dict[str, dict]:
    """从东财基金档案抓各 ETF 的【最新已公布净值】与净值日期。

    只取净值/净值日期(不取市价 —— 盘中要的是实时价, 日线市价是历史的)。
    """
    from collector.nasdaq_collector import _call, _parse_em_nav_row, pool_codes
    import akshare as ak

    codes = codes or pool_codes(cfg)
    raw = _call(lambda: ak.fund_etf_fund_daily_em(), "东财ETF净值", timeout=60.0, retries=2)
    if raw is None or raw.empty:
        log.warning("东财净值接口失败, 净值基准本次为空")
        return {}
    raw = raw.copy()
    raw["基金代码"] = raw["基金代码"].astype(str).str.zfill(6)
    out = {}
    for _, r in raw[raw["基金代码"].isin(codes)].iterrows():
        _, nav, nav_date, official = _parse_em_nav_row(r)
        if nav and nav_date:
            out[str(r["基金代码"]).zfill(6)] = {
                "nav": float(nav), "nav_date": str(nav_date),
                "official_rate": official,
            }
    return out


def load_nav_basis(cfg: dict, refresh: bool = False,
                   codes: Optional[List[str]] = None) -> Dict[str, dict]:
    """读当日净值基准；非当日或 refresh=True 时重抓。预览只在内存中使用新值。

    盘中每半小时都要用净值, 但净值一天只更新一次 —— 不缓存就是每半小时打一次
    东财接口, 既慢又容易被限流。缓存键是【日期】, 跨天自动失效。
    """
    p = _nav_basis_path(cfg)
    today = datetime.now().strftime("%Y-%m-%d")
    if not refresh and p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("asof") == today and d.get("basis"):
                return d["basis"]
            # 缓存是旧的 → 若是当天首次刷新, 重抓
        except Exception as e:
            log.warning(f"净值缓存读取失败, 重抓: {e}")
    basis = fetch_nav_basis(cfg, codes)
    if basis and not cfg.get("_preview"):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"asof": today, "basis": basis}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        except Exception as e:
            log.warning(f"净值缓存写入失败(不影响本次使用): {e}")
    return basis


# ------------------------------------------------------------------ 公平净值与溢价
def fair_value(cfg: dict, code: str, basis: Optional[dict] = None) -> dict:
    """某只 ETF 的估算公平净值(决策时点可得)。

    fair = nav(最新公布) × NDX(最新收盘) / NDX(净值日)
    净值日与 NDX 最新收盘同日时比值=1(常态), 长假缺口时自动把净值推平。
    严禁引入 nav_date 之后才发生的任何价格。
    """
    from collector.nasdaq_collector import load_series, _estimate_iopv

    basis = basis if basis is not None else load_nav_basis(cfg)
    b = basis.get(str(code).zfill(6))
    if not b:
        return {"fair": None, "nav": None, "nav_date": None, "nav_gap_days": None,
                "official_rate": None, "note": "无净值基准"}
    nav, nav_date = float(b["nav"]), pd.Timestamp(b["nav_date"])
    idx = load_series(cfg, "NDX")
    gap = None
    if not idx.empty:
        d = idx.copy()
        d["date"] = pd.to_datetime(d["date"])
        gap = int((d["date"].max() - nav_date).days)
    fair = _estimate_iopv(nav, nav_date, idx)
    return {
        "fair": None if fair is None else float(fair),
        "nav": nav, "nav_date": str(nav_date.date()),
        "idx_last": (str(pd.to_datetime(idx["date"]).max().date()) if not idx.empty else None),
        "nav_gap_days": gap, "official_rate": b.get("official_rate"),
        "note": "" if (gap in (None, 0)) else f"净值日与最新美股收盘相差 {gap} 天(已按指数涨幅推平)",
    }


# ------------------------------------------------------------------ 期指领先量
def intraday_lead(cfg: dict, fut: pd.DataFrame) -> dict:
    """外盘期指盘中涨跌 —— 决策时点可观测的合法领先量(双口径, 不做武断取舍)。

    定义(以 NQ 为例), 两个口径同时给出:
      A) nq_lead       = 报价现价 / 报价昨收 - 1
         · 同一份报价里的两个字段 → 不存在合约换月错配, 且与任何行情软件上
           显示的"涨跌幅"一致(用户可自行核对)。
      B) nq_lead_daily = 报价现价 / 本地日线[最后一根日期 < 今日]的收盘 - 1
         · 与因子层用同一份日线, 口径可复现; 日线已用 corr(NQ_ret, NDX_ret)=+0.953
           交叉验证过是"同一场美股交易"。

    为什么两个都留着, 而不是选一个: 实测两者相差约 0.8%(报价昨收 30969.5 vs
    日线 2026-10-08 收盘 31231.5)。可能是①合约换月 ②新浪"昨结"口径差
    ③日线标注错位 —— 单次快照无法区分。用一次快照去猜、然后把它当作"已解决",
    正是本项目最贵那个 bug(nq_lead 未来函数)的成因。所以:
      · 两个数都算、都落盘(见 _append_realtime 的 nq_lead / nq_lead_daily),
        累积若干天后一眼就能看出偏离是【恒定】还是【随日收益波动】——
        恒定=口径差(无害), 随日收益波动=真的滞后了一天(有害)。
      · 偏离 > 0.5% 时在简报里标注。
      · 该量【没有历史样本】, 因此绝不进入因子 score(见 nasdaq_intraday 的用法),
        只允许展示与累积，不影响买入价或数量。
    """
    out = {"nq_lead": None, "nq_lead_daily": None, "by_sym": {}, "cross_check": None,
           "notes": []}
    if fut is None or fut.empty:
        out["notes"].append("外盘期指实时不可用")
        return out
    by = {r["sym"]: r for _, r in fut.iterrows()}
    for sym, r in by.items():
        out["by_sym"][sym] = {"price": r["price"], "pct": r["pct"],
                              "prev_close": r["prev_close"], "name": r["name"],
                              "time": r.get("time", "")}
    nq = by.get("NQ")
    if nq is None or nq.get("pct") is None:
        out["notes"].append("NQ 期指缺失")
        return out
    out["nq_lead"] = float(nq["pct"])

    # 口径 B: 用本地日线中严格早于今日的最后一根(今日那根是未走完的盘中 bar, 不可用)
    try:
        from collector.nasdaq_collector import load_series
        d = load_series(cfg, "NQ")
        if d is not None and not d.empty:
            d = d.copy()
            d["date"] = pd.to_datetime(d["date"])
            prev = d[d["date"] < pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))]
            if not prev.empty:
                lc = float(prev.iloc[-1]["close"])
                lc_date = str(prev.iloc[-1]["date"].date())
                if lc > 0:
                    out["nq_lead_daily"] = round(float(nq["price"]) / lc - 1.0, 6)
                out["cross_check"] = {
                    "daily_close": lc, "daily_date": lc_date,
                    "quote_prev": float(nq["prev_close"]) if nq.get("prev_close") else None,
                    "level_deviation": (round(abs(float(nq["prev_close"]) / lc - 1.0), 5)
                                        if nq.get("prev_close") and lc else None),
                }
                if out["nq_lead_daily"] is not None:
                    dev = abs(out["nq_lead"] - out["nq_lead_daily"])
                    out["cross_check"]["lead_deviation"] = round(dev, 5)
                    if dev > 0.005:
                        out["notes"].append(
                            f"NQ 期指两个口径的盘中涨跌相差 {dev:.2%}"
                            f"(报价昨结 {nq['prev_close']:.0f} / 日线{lc_date}收盘 {lc:.0f})"
                            f"→ 已记录累积, 未判定谁对")
    except Exception as e:
        log.debug(f"NQ 日线交叉校验跳过: {e}")
    return out


# ------------------------------------------------------------------ 快照
def snapshot(cfg: dict, save: bool = True, refresh_basis: bool = False) -> dict:
    """采一次盘中快照, 返回结构化结果(可选落盘)。

    返回 {
      asof, notes[], etf: DataFrame[code,name,price,pct,bid,ask,amount,fair,premium,...],
      futures: DataFrame, lead {...}
    }
    """
    from collector.nasdaq_collector import (pool_codes, premium_percentile,
                                            premium_regime)

    notes: List[str] = []
    codes = pool_codes(cfg)
    etf = pd.DataFrame()
    fut = pd.DataFrame()
    # ETF 与期指行情彼此独立，可以并发采集。
    f_etf = _EXEC.submit(fetch_etf_realtime, codes)
    f_fut = _EXEC.submit(fetch_futures_realtime)
    try:
        etf = f_etf.result(timeout=SINA_TIMEOUT + 8)
    except Exception as e:
        notes.append(f"ETF 实时行情获取失败({type(e).__name__}), 本次无盘中价")
    try:
        fut = f_fut.result(timeout=SINA_TIMEOUT + 8)
    except Exception as e:
        notes.append(f"外盘期指实时获取失败({type(e).__name__})")

    basis = load_nav_basis(cfg, refresh=refresh_basis, codes=codes)
    rows = []
    if not etf.empty:
        for _, r in etf.iterrows():
            fv = fair_value(cfg, r["code"], basis=basis)
            fair = fv.get("fair")
            prem = (r["price"] / fair - 1.0) if (fair and fair > 0) else None
            # 溢价定位分两个口径, 用途不同, 不许混:
            #   premium_pctile     = 近 60 交易日分位 + anchor/sigma/z ← 【决策用】
            #   premium_pctile_all = 全历史分位                        ← 仅参考("十几年来多罕见")
            # 只用全历史会把当前 regime 的常态误报成 99 分位(见 premium_percentile 的注释)。
            pctile = pctile_all = None
            rg = None
            if prem is not None:
                try:
                    # asof=今日 → 窗口严格只用【已完成】的交易日。盘中当日溢价还没
                    # 回填入库, 但万一有脏数据也不许进窗口(否则就是用当天信息算锚)。
                    rg = premium_regime(cfg, r["code"], premium=prem,
                                        asof=datetime.now().strftime("%Y-%m-%d"))
                    if rg:
                        pctile = rg.get("pctile")
                except Exception as e:
                    log.debug(f"溢价 regime 失败 {r['code']}: {e}")
                try:
                    pctile_all = premium_percentile(cfg, r["code"], prem)
                except Exception as e:
                    log.debug(f"溢价全历史分位失败 {r['code']}: {e}")
            rg = rg or {}
            rows.append({
                "code": r["code"], "name": r["name"], "price": r["price"], "pct": r["pct"],
                "bid": r["bid"], "ask": r["ask"], "amount": r["amount"],
                "volume": r["volume"], "prev_close": r["prev_close"], "date": r["date"], "time": r["time"],
                "fair": fair, "nav": fv.get("nav"), "nav_date": fv.get("nav_date"),
                "nav_gap_days": fv.get("nav_gap_days"),
                "premium": prem, "premium_pctile": pctile,
                "premium_pctile_all": pctile_all,
                "premium_anchor": rg.get("anchor"), "premium_sigma": rg.get("sigma"),
                "premium_z": rg.get("z"), "premium_regime_n": rg.get("n"),
                "fair_note": fv.get("note", ""),
            })
    if not etf.empty and not rows:
        notes.append("实时行情拿到了但全部停牌/无价")

    lead = intraday_lead(cfg, fut)
    notes += lead.get("notes", [])
    asof = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    threshold = (cfg.get("nasdaq", {}).get("intraday") or {}).get("quote_fresh_after", "10:30")
    for row in rows:
        freshness = quote_freshness(row, now=asof, fresh_after=threshold)
        row.update(quote_state=freshness["state"], quote_stale_reason=freshness["reason"])
    snap = {"asof": asof, "etf": pd.DataFrame(rows), "futures": fut, "lead": lead, "notes": notes}

    if save and not cfg.get("_preview"):
        try:
            _append_realtime(cfg, snap)
        except Exception as e:
            log.warning(f"实时快照落盘失败(不影响本次使用): {e}")
    return snap


def _realtime_path(cfg: dict) -> Path:
    from collector.nasdaq_collector import nasdaq_dir
    return nasdaq_dir(cfg) / "realtime.parquet"


def _append_realtime(cfg: dict, snap: dict) -> None:
    """追加到 realtime.parquet(按 ts+code 去重)。

    这张表现在是"只读累积": 它是未来给 nq 盘中领先量做 IC 校验的唯一样本来源,
    所以哪怕当下没用上, 也要每天稳稳地攒。
    """
    etf = snap.get("etf")
    if etf is None or etf.empty:
        return
    ts = pd.Timestamp(snap["asof"])
    rows = etf.copy()
    rows = rows.rename(columns={"date": "quote_date", "time": "quote_time"})
    rows["ts"] = ts
    lead = snap.get("lead") or {}
    rows["nq_lead"] = lead.get("nq_lead")
    # 第二个口径也落盘: 累积几天就能判定"报价昨结 vs 日线收盘"的偏离是恒定口径差
    # (无害)还是随日收益波动(说明报价滞后一天, 有害)。这是唯一能自证的途径。
    rows["nq_lead_daily"] = lead.get("nq_lead_daily")
    cc = lead.get("cross_check") or {}
    rows["nq_level_dev"] = cc.get("level_deviation")
    fut = snap.get("futures")
    if fut is not None and not fut.empty:
        fm = {r["sym"]: r for _, r in fut.iterrows()}
        for sym in ("NQ", "ES", "VX", "CL", "GC"):
            if sym in fm:
                rows[f"fut_{sym}"] = fm[sym]["price"]
                rows[f"fut_{sym}_pct"] = fm[sym]["pct"]
    cols = ["prev_close", "volume", "quote_date", "quote_time", "quote_state", "quote_stale_reason", "ts", "code", "name", "price", "pct", "fair", "nav", "nav_date", "premium",
            "premium_pctile", "premium_pctile_all",
            "premium_anchor", "premium_sigma", "premium_z", "premium_regime_n",
            "nq_lead", "nq_lead_daily", "nq_level_dev"] \
        + [c for c in rows.columns if c.startswith("fut_")]
    rows = rows[[c for c in cols if c in rows.columns]]
    p = _realtime_path(cfg)
    if p.exists():
        try:
            old = pd.read_parquet(p)
            old["ts"] = pd.to_datetime(old["ts"])
            out = pd.concat([old, rows], ignore_index=True)
        except Exception:
            out = rows
    else:
        out = rows
    out = out.drop_duplicates(subset=["ts", "code"], keep="last").sort_values(["ts", "code"])
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p, index=False)
    log.info(f"实时快照已落盘: {len(rows)} 只 @ {ts:%Y-%m-%d %H:%M} → {p.name}")


def load_realtime(cfg: dict, day: Optional[str] = None) -> pd.DataFrame:
    """读实时快照历史(可按日期过滤)。"""
    p = _realtime_path(cfg)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["ts"] = pd.to_datetime(df["ts"])
    if day:
        df = df[df["ts"].dt.strftime("%Y-%m-%d") == str(day)]
    return df.sort_values("ts").reset_index(drop=True)
