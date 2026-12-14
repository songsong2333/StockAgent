"""盘中 ETF 策略简报: 结合实时行情和组合信号输出本地简报。

数据源(带降级, 全部公开免费):
  - 指数实时: 新浪 stock_zh_index_spot_sina (稳定不限流, 主源)
  - 涨跌家数/涨停: 乐咕 stock_market_activity_legu
  - 板块涨跌: 东财 stock_board_industry_name_em (间歇限流, 失败即降级注明)
  - 北向资金: 东财 stock_hsgt_fund_flow_summary_em (2024-08 起实时净买额停止披露, 如实注明)
  - ETF 实时价: 东财 fund_etf_spot_em (可选, 失败降级省略)
策略信号复用 strategy.entry_exit.generate_live_signals (纳指防崩+新能源趋势组合)。

诚实护栏: 只呈现规则化信号与数据摘要, 不夸大不给买卖承诺, 附"非投资建议";
数据降级/截止时间如实标注。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime
from typing import Dict, List, Optional, Tuple

import pandas as pd

from common import load_config, setup_logger, resolve_data_path

log = setup_logger("live.intraday_brief")

# 监控指数(新浪代码): 名称展示用前5个, 深证综指仅用于统计两市成交额
INDEX_WATCH = [
    ("sh000001", "上证指数"),
    ("sz399001", "深证成指"),
    ("sz399006", "创业板指"),
    ("sh000688", "科创50"),
    ("sh000300", "沪深300"),
]
AMOUNT_INDEX = ("sz399106", "深证综指")  # 深市全市场成交额

# 信号 action -> (操作建议, 理由模板)
ADVICE_MAP = {
    "进场":   ("加仓/新进", "强势确认(突破+趋势质量+放量)"),
    "持有":   ("持有", ""),
    "观望":   ("观望", "趋势未确认, 不硬进"),
    "刚离场": ("减仓/离场", "最新K线触发离场信号"),
    "避险":   ("减仓/避险", "跌破长期均线, 收复前不追"),
    "无数据": ("观望(缺数据)", "信号数据缺失, 先人工检查"),
}
ACTION_ICON = {"进场": "🟢", "持有": "🔵", "观望": "⚪", "刚离场": "🔴",
               "避险": "🛡️", "无数据": "⚠️"}


# ------------------------------------------------------------------ 时段判断
def in_trading_window(now: datetime = None) -> bool:
    """A股连续竞价时段: 9:30-11:30 / 13:00-15:00 (仅时刻, 不含日期判断)。"""
    t = (now or datetime.now()).time()
    return (dtime(9, 30) <= t <= dtime(11, 30)) or (dtime(13, 0) <= t <= dtime(15, 0))


def is_trade_day(date_str: str = None) -> bool:
    """交易日判断(新浪交易日历, 失败降级为仅周末判断)。"""
    from collector.aux_collector import is_trade_date
    date_str = date_str or datetime.now().strftime("%Y-%m-%d")
    return is_trade_date(date_str)


# ------------------------------------------------------------------ 数据采集
_EXEC = ThreadPoolExecutor(max_workers=4)


def _call(fn, name: str, timeout: float, retries: int = 2, wait: float = 2.0):
    """带硬超时的网络调用(akshare 底层 requests 无 timeout, 东财挂起会拖死整轮)。

    超时/异常都重试; 最终失败返回 None。超时挂死的线程不回收, 进程结束自然清理。
    """
    for i in range(retries):
        try:
            return _EXEC.submit(fn).result(timeout=timeout)
        except Exception as e:
            kind = "超时" if "Timeout" in type(e).__name__ or "timeout" in str(e) else type(e).__name__
            log.warning(f"{name} 第{i+1}次失败({kind}): {str(e)[:80]}")
            if i < retries - 1:
                time.sleep(wait)
    return None


def fetch_indices() -> Tuple[pd.DataFrame, List[str]]:
    """指数实时行情(新浪主源)。返回 (df, 降级说明)。

    df 列: code/name/price/pct/amount(元)
    """
    import akshare as ak
    notes = []
    df = _call(lambda: ak.stock_zh_index_spot_sina(), "新浪指数实时", timeout=30)
    if df is None or df.empty:
        raise RuntimeError("指数实时行情获取失败(新浪源)")
    codes = [c for c, _ in INDEX_WATCH] + [AMOUNT_INDEX[0]]
    sel = df[df["代码"].isin(codes)].copy()
    out = pd.DataFrame({
        "code": sel["代码"], "name": sel["名称"],
        "price": pd.to_numeric(sel["最新价"], errors="coerce"),
        "pct": pd.to_numeric(sel["涨跌幅"], errors="coerce"),
        "amount": pd.to_numeric(sel["成交额"], errors="coerce"),
    })
    missing = set(codes) - set(out["code"])
    if missing:
        notes.append(f"部分指数缺数据: {','.join(sorted(missing))}")
    return out, notes


def fetch_breadth() -> Tuple[Optional[Dict], List[str]]:
    """涨跌家数/涨停跌停(乐咕)。"""
    import akshare as ak
    df = _call(lambda: ak.stock_market_activity_legu(), "乐咕涨跌家数", timeout=30)
    if df is None or df.empty:
        return None, ["涨跌家数暂不可用"]
    d = dict(zip(df["item"].astype(str), df["value"]))
    try:
        return {
            "up": float(d.get("上涨", 0)), "down": float(d.get("下跌", 0)),
            "flat": float(d.get("平盘", 0)),
            "zt": float(d.get("涨停", 0)), "dt": float(d.get("跌停", 0)),
            "asof": str(d.get("统计日期", "")),
        }, []
    except Exception as e:
        return None, [f"涨跌家数解析失败: {str(e)[:40]}"]


def fetch_sectors(topn: int = 2) -> Tuple[Optional[Tuple[List, List]], List[str]]:
    """东财行业板块涨幅榜头尾。失败降级。"""
    import akshare as ak
    df = _call(lambda: ak.stock_board_industry_name_em(), "东财板块行情", timeout=45)
    if df is None or df.empty:
        return None, ["板块数据暂不可用(东财限流)"]
    try:
        df = df.dropna(subset=["涨跌幅"])
        df["涨跌幅"] = pd.to_numeric(df["涨跌幅"], errors="coerce")
        df = df.dropna(subset=["涨跌幅"]).sort_values("涨跌幅", ascending=False)
        top = [(r["板块名称"], float(r["涨跌幅"])) for _, r in df.head(topn).iterrows()]
        bottom = [(r["板块名称"], float(r["涨跌幅"])) for _, r in df.tail(topn).iterrows()]
        return (top, bottom), []
    except Exception as e:
        return None, [f"板块解析失败: {str(e)[:40]}"]


def fetch_northbound() -> Tuple[str, List[str]]:
    """北向资金说明文本。2024-08 起交易所不再盘中实时披露北向净买额, 如实注明。"""
    import akshare as ak
    df = _call(lambda: ak.stock_hsgt_fund_flow_summary_em(), "北向资金", timeout=20)
    if df is None or df.empty:
        return "北向资金: 数据暂不可用", ["北向数据获取失败"]
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        nb = df[(df["资金方向"] == "北向") & (df["交易日"].astype(str).str[:10] == today)]
        net = pd.to_numeric(nb["成交净买额"], errors="coerce").sum() if not nb.empty else None
        if net is None or abs(float(net)) < 1e-6:
            return "北向资金: 盘中实时净买额已停止披露(仅盘后公布成交额)", []
        return f"北向资金: 今日成交净买额 {float(net):.2f} 亿元", []
    except Exception as e:
        return "北向资金: 解析异常", [f"北向解析失败: {str(e)[:40]}"]


def fetch_etf_prices(codes: List[str]) -> Tuple[Dict[str, Dict], List[str]]:
    """ETF 实时价(东财, 可选)。返回 code -> {price, pct}。失败降级省略。"""
    import akshare as ak
    df = _call(lambda: ak.fund_etf_spot_em(), "东财ETF实时", timeout=45)
    if df is None or df.empty:
        return {}, ["ETF实时价暂不可用(东财限流), 价格请查行情软件"]
    try:
        df["代码"] = df["代码"].astype(str).str.zfill(6)
        sel = df[df["代码"].isin(codes)]
        out = {}
        for _, r in sel.iterrows():
            out[str(r["代码"])] = {
                "price": float(pd.to_numeric(r["最新价"], errors="coerce")),
                "pct": float(pd.to_numeric(r["涨跌幅"], errors="coerce")),
            }
        return out, []
    except Exception as e:
        return {}, [f"ETF实时价解析失败: {str(e)[:40]}"]


def collect_snapshot(cfg: dict) -> Tuple[dict, List[str]]:
    """汇总盘中快照。返回 (snapshot, 降级说明列表)。指数失败抛异常。"""
    notes: List[str] = []
    idx, n1 = fetch_indices()
    notes += n1
    breadth, n2 = fetch_breadth()
    notes += n2
    sectors, n3 = fetch_sectors()
    notes += n3
    nb_text, n4 = fetch_northbound()
    notes += n4
    etf_codes = [p.get("etf", "") for p in
                 cfg.get("entry_exit", {}).get("portfolio", []) if p.get("etf")]
    etf_px, n5 = fetch_etf_prices(etf_codes)
    notes += n5
    return {"indices": idx, "breadth": breadth, "sectors": sectors,
            "northbound": nb_text, "etf_px": etf_px}, notes


# ------------------------------------------------------------------ 消息组装
def _fmt_amount(v: float) -> str:
    return f"{v / 1e8:.0f}亿" if pd.notna(v) else "-"


def _market_lines(snap: dict) -> List[str]:
    idx = snap["indices"].set_index("code")
    lines = []
    for code, name in INDEX_WATCH:
        if code not in idx.index:
            continue
        r = idx.loc[code]
        lines.append(f"{name} {r['price']:.2f} ({r['pct']:+.2f}%)")
    # 两市成交额 = 沪市(上证综指) + 深市全市场(深证综指)
    amt = 0.0
    ok = False
    for c in ("sh000001", AMOUNT_INDEX[0]):
        if c in idx.index and pd.notna(idx.loc[c, "amount"]):
            amt += float(idx.loc[c, "amount"]); ok = True
    if ok:
        lines.append(f"两市成交 {_fmt_amount(amt)}")
    b = snap.get("breadth")
    if b:
        lines.append(f"涨{b['up']:.0f}/跌{b['down']:.0f}家, 涨停{b['zt']:.0f}/跌停{b['dt']:.0f}")
    if snap.get("sectors"):
        top, bottom = snap["sectors"]
        t = " ".join(f"{n}{p:+.1f}%" for n, p in top)
        d = " ".join(f"{n}{p:+.1f}%" for n, p in bottom)
        lines.append(f"领涨板块: {t}")
        lines.append(f"领跌板块: {d}")
    lines.append(snap.get("northbound", ""))
    return [l for l in lines if l]


def _breadth_note(b: Optional[Dict]) -> str:
    """一句话情绪注脚(诚实描述, 不做预测)。"""
    if not b:
        return ""
    up, down, zt = b["up"], b["down"], b["zt"]
    if down > up * 1.5:
        return "📉 跌家数明显占多, 盘面情绪偏弱, 追高需谨慎"
    if up > down * 1.5 and zt >= 50:
        return "🔥 涨家数占多且涨停较多, 情绪偏热, 注意过热回落风险"
    if up > down * 1.5:
        return "📈 涨家数占多, 市场情绪偏暖"
    return "⚖️ 涨跌家数正常, 情绪中性"


def _signal_lines(signals: List[dict], etf_px: Dict[str, Dict],
                  crash_ma: int = 200) -> List[str]:
    """每个标的一行: 建议 + ETF代码名称 + 核心理由。"""
    lines = []
    for s in signals:
        action = s.get("action", "无数据")
        advice, reason = ADVICE_MAP.get(action, ("观望", ""))
        icon = ACTION_ICON.get(action, "")
        role = s.get("role", "")
        tag = "" if role != "watch" else "(观察)"
        head = f"{icon} {advice}{tag} | {s['board']}ETF {s['etf']}"
        if s.get("weight"):
            head += f"(配比{s['weight']:.0%})"
        # 实时价(可得时)
        px = etf_px.get(str(s.get("etf", "")))
        if px:
            head += f" 现价{px['price']:.3f}({px['pct']:+.1f}%)"
        # 理由
        parts = []
        if action == "持有" and s.get("mode") == "crash_guard":
            ma_v = s.get("ma_long")
            parts.append(f"站上MA{crash_ma}({ma_v:.0f}), 防崩模式默认持有" if ma_v
                         else "防崩模式默认持有")
        elif action == "持有" and s.get("trail_stop"):
            parts.append(f"持仓中, 移动止损{s['trail_stop']:.2f}(跌破才离场)")
        elif action == "避险":
            ma_v = s.get("ma_long")
            parts.append(f"跌破MA{crash_ma}({ma_v:.0f})" if ma_v else "趋势破位")
        elif action == "观望" and s.get("er") is not None:
            parts.append(f"趋势质量ER {s['er']:.2f} 未达门槛")
        elif reason:
            parts.append(reason)
        asof = s.get("as_of")
        if asof is not None:
            parts.append(f"信号截至{pd.Timestamp(asof):%m-%d}")
        lines.append(f"{head}\n    理由: {'; '.join(parts)}" if parts else head)
    return lines


def build_brief(cfg: dict, snap: dict, signals: List[dict], notes: List[str],
                now: datetime = None) -> str:
    """组装本地简报。"""
    now = now or datetime.now()
    lines = [f"📊 A股盘中 ETF 简报 | {now:%m-%d %H:%M}",
             "━" * 18,
             "【盘面数据】"]
    lines += [f"· {l}" for l in _market_lines(snap)]
    note = _breadth_note(snap.get("breadth"))
    if note:
        lines.append(note)
    lines += ["", "【ETF 策略】(规则信号: 纳指防崩+新能源趋势组合)"]
    crash_ma = int(cfg.get("entry_exit", {}).get("crash_ma_long", 200))
    lines += _signal_lines(signals, snap.get("etf_px", {}), crash_ma=crash_ma)
    crash_alerts = [s["board"] for s in signals if s.get("crash_alert")]
    if crash_alerts:
        lines.append(f"🚨 美债收益率曲线倒挂中(衰退领先预警, 非精确择时): 注意 {', '.join(crash_alerts)} 敞口")
    foot = [f"⏱ 数据时间 {now:%H:%M}; 信号为规则化输出, 历史验证不保证未来, 非投资建议。"]
    if notes:
        foot.append("⚠️ 数据降级: " + "; ".join(dict.fromkeys(notes)))
    lines += [""] + foot
    return "\n".join(lines)


# ------------------------------------------------------------------ 主流程
def _refresh_impl(cfg: dict) -> List[str]:
    from collector.index_min_collector import update_all_min, update_arsenal_daily
    notes = []
    try:
        _, failed = update_all_min(cfg)
        if failed:
            notes.append(f"60min部分失败({','.join(failed)})用缓存")
    except Exception as e:
        notes.append(f"60min采集异常({str(e)[:40]})用缓存")
    try:
        _, failed = update_arsenal_daily(cfg)
        if failed:
            notes.append(f"武器库部分失败({','.join(failed)})用缓存")
    except Exception as e:
        notes.append(f"武器库采集异常({str(e)[:40]})用缓存")
    return notes


def refresh_signal_data(cfg: dict, timeout: float = 300.0) -> List[str]:
    """更新信号所需数据(60min + 日线武器库, 新浪源)。整体限时, 失败/超时用缓存。"""
    try:
        return _EXEC.submit(_refresh_impl, cfg).result(timeout=timeout)
    except Exception as e:
        kind = "超时" if "imeout" in type(e).__name__ else type(e).__name__
        log.warning(f"信号数据刷新{kind}, 用现有缓存: {str(e)[:80]}")
        return [f"信号数据刷新{kind}, 用缓存(信号可能滞后)"]


def run(force: bool = False, dry_run: bool = False) -> int:
    """检查时段、采集行情、输出简报。返回 0 正常 / 1 跳过 / 2 失败。"""
    cfg = load_config()
    now = datetime.now()

    if not force:
        if not is_trade_day(now.strftime("%Y-%m-%d")):
            log.info("今日非交易日(节假日/周末), 跳过")
            return 1
        if not in_trading_window(now):
            log.info(f"当前 {now:%H:%M} 不在交易时段(9:30-11:30/13:00-15:00), 跳过")
            return 1

    notes: List[str] = []
    if dry_run:
        cfg = {**cfg, "_preview": True}
        notes.append("预览仅查询实时快照，策略信号使用本地缓存")
    else:
        log.info("更新信号数据(60min + 日线武器库)...")
        notes += refresh_signal_data(cfg)

    log.info("采集盘中快照(指数/涨跌家数/板块/北向/ETF价)...")
    try:
        snap, snap_notes = collect_snapshot(cfg)
    except Exception as e:
        log.error(f"盘中快照失败, 本轮放弃: {e}")
        return 2
    notes += snap_notes

    log.info("生成组合信号...")
    try:
        from strategy.entry_exit import generate_live_signals
        signals = generate_live_signals(cfg)
    except Exception as e:
        log.error(f"信号生成失败: {e}")
        return 2

    now = datetime.now()  # 数据就绪时刻, 作为简报时间戳
    text = build_brief(cfg, snap, signals, notes, now)
    print("\n" + text + "\n")

    if not dry_run:
        out = resolve_data_path("data/cache/intraday_brief_latest.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0
