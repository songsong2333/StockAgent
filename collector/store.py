"""周期探索平台 —— 统一序列存储与读取抽象。

核心理念: 一切皆时间序列。ETF / 行业指数 / 港股 / 商品 / 宏观 / 气候 统一成
``(id, level_series)`` 宽面板, 后续 seasonality / discovery / regime / attribution
模块只认这个抽象, 不关心数据来源。这是"探索"的地基 —— 任何序列都能扔进同一池子扫描。

数据落位(由各 collector 写入, 本模块只读):
  data/etf/<code>.parquet   ETF + 行业指数(日 OHLCV, 列含 close)
  data/hk/<id>.parquet      港股(日 OHLCV, 列含 close)
  data/store/<id>.parquet   替代数据(月频单值, 列 [date, value])

universe_panel() 把多类序列对齐到同一频率(月/周), 返回 level 面板 + 名称 + 元信息
(category/kind/inception/n)。kind 决定分析层如何做变换: price→用收益(pct_change),
rate/level→用其本身或差分(驱动归因时由调用方显式选择, 这里只如实暴露 level)。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from common import setup_logger, load_config, resolve_data_path

log = setup_logger("collector.store")

# 日期列候选名(不同来源命名不一)
_DATE_COLS = ("date", "日期", "统计时间", "TRADE_DATE", "datetime", "time")


def _resample(s: pd.Series, freq: str) -> pd.Series:
    """重采样到目标频率: 日频价取期末最后一值; 已是低频则取期末对齐。

    M → 月末(ME), W → 周五(W-FRI)。价格取 last; 对已是月频的 rate 同样取 last 对齐。
    """
    s = s.dropna()
    if s.empty:
        return s
    idx = pd.to_datetime(s.index, errors="coerce")
    s = pd.Series(s.values, index=idx).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if freq == "M":
        return s.resample("ME").last()
    if freq == "W":
        return s.resample("W-FRI").last()
    return s


def _load_parquet_series(path: Path, value_col: str = "close") -> Optional[pd.Series]:
    """读单只 parquet → Series(索引 date, 值=value_col)。失败/缺列返回 None。"""
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        log.warning(f"读取 {path.name} 失败: {e}")
        return None
    if df is None or df.empty:
        return None
    # 定位日期列
    date_col = next((c for c in _DATE_COLS if c in df.columns), df.columns[0])
    # 定位值列
    col = value_col if value_col in df.columns else next(
        (c for c in ("close", "value", "收盘", "price") if c in df.columns), df.columns[-1])
    s = pd.to_numeric(df[col], errors="coerce")
    s.index = pd.to_datetime(df[date_col], errors="coerce")
    return s.dropna()


def _alt_kind(item: dict, category: str) -> str:
    """替代序列的 kind: price(用收益) vs rate(用水平/差分)。

    商品=price; 宏观/气候=rate; 能源里油价=price、用电量同比=rate。
    """
    sid = str(item.get("id", ""))
    if category == "commodity":
        return "price"
    if category == "energy" and "price" in sid:
        return "price"
    return "rate"


def load_alt_registry(cfg: dict) -> dict:
    """港股及替代数据采集与分析共用的序列配置。"""
    path = resolve_data_path(cfg.get("cycle", {}).get("alt_file", "config/alt_sources.yaml"))
    if not path.exists():
        return {}
    return load_config(path) or {}


# ============== 主入口: 对齐多类序列成面板 ==============
def universe_panel(cfg: dict, categories: Optional[list] = None,
                   freq: Optional[str] = None):
    """读取多类序列, 对齐成 level 宽面板。

    返回 (panel, names, meta):
      panel  DataFrame[index=日期(freq对齐), columns=id] = 序列水平值(价格点位/利率/ONI等)
      names  {id: 显示名}
      meta   {id: {category, kind, inception, n_obs}}

    缺失序列(未采集)静默跳过, 不阻塞分析(增量可用)。
    """
    cc = cfg.get("cycle", {})
    categories = categories or cc.get("universe_categories", ["broad", "sector", "seasonal"])
    freq = freq or cc.get("freq", "M")

    paths = cfg.get("paths", {})
    series, names, meta = {}, {}, {}

    def add_series(path: Path, name: str, category: str, kind: str, column: str):
        values = _load_parquet_series(path, column)
        if values is None:
            return
        sid = path.stem
        series[sid] = _resample(values, freq)
        names[sid] = name
        meta[sid] = {
            "category": category, "kind": kind, "n_obs": len(values),
            "inception": values.index.min().strftime("%Y-%m-%d") if not values.empty else None,
        }

    etf_cats = [c for c in categories if c in ("broad", "sector", "seasonal")]
    if etf_cats:
        try:
            from collector.etf_collector import load_etf_pool
            pool = load_etf_pool(cfg)
        except Exception as e:
            log.warning(f"读 etf_pool 失败: {e}")
            pool = {}
        etf_dir = resolve_data_path(paths.get("etf_dir", "data/etf"))
        for grp in etf_cats:
            for item in pool.get(grp) or []:
                code = item["code"]
                add_series(etf_dir / f"{code}.parquet", item.get("name", code), grp, "price", "close")

    alt_cats = [c for c in categories if c in ("macro", "energy", "commodity", "climate")]
    if "hk" in categories or alt_cats:
        registry = load_alt_registry(cfg)
        if "hk" in categories:
            hk_dir = resolve_data_path(paths.get("hk_dir", "data/hk"))
            hk_names = {item["id"]: item.get("name", item["id"]) for item in registry.get("hk") or []}
            for path in sorted(hk_dir.glob("*.parquet")):
                add_series(path, hk_names.get(path.stem, path.stem), "hk", "price", "close")

        store_dir = resolve_data_path(paths.get("store_dir", "data/store"))
        for grp in alt_cats:
            for item in registry.get(grp) or []:
                sid = str(item.get("id", "")).strip()
                if sid:
                    add_series(store_dir / f"{sid}.parquet", item.get("name", sid),
                               grp, _alt_kind(item, grp), "value")

    if not series:
        log.warning("universe_panel: 无可用序列(可能尚未采集)。先跑 scripts/init_cycle.py。")
        return pd.DataFrame(), {}, {}

    panel = pd.DataFrame(series).sort_index()
    panel.index = pd.DatetimeIndex(panel.index)
    log.info(f"universe_panel: {panel.shape[1]} 序列 × {panel.shape[0]} {freq} 期, "
             f"区间 {panel.index.min().date()}~{panel.index.max().date()}")
    return panel, names, meta
