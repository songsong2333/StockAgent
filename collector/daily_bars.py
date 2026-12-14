"""A 股、指数和 ETF 共用的日线字段与增量缓存。"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from common import ensure_dir, setup_logger

log = setup_logger("collector.daily_bars")

# 新浪返回英文列，东财返回中文列。按相同顺序保留数据源实际提供的字段。
_COLUMNS = {
    "日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    "成交量": "volume", "成交额": "amount", "换手率": "turnover",
}
BAR_FIELDS = [field for field in _COLUMNS.values() if field != "date"]


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=_COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    fields = [field for field in BAR_FIELDS if field in df]
    for field in fields:
        df[field] = pd.to_numeric(df[field], errors="coerce")
    return df[["date", *fields]].sort_values("date").drop_duplicates("date", ignore_index=True)


def update_bars(path: Path, start: str, end: str, fetch: Callable[[str], pd.DataFrame],
                *, strict_cache: bool = False) -> bool:
    """从缓存末日的次日续采。有可用历史但无新增时，保留原文件并返回成功。"""
    old = pd.DataFrame()
    if path.exists():
        try:
            old = pd.read_parquet(path)
            if not old.empty:
                old["date"] = pd.to_datetime(old["date"])
                last = old["date"].max()
                if last >= pd.Timestamp(end):
                    return True
                start = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        except Exception as exc:
            if strict_cache:
                raise
            log.warning(f"读取 {path.name} 失败，从 {start} 重新采集: {exc}")
            old = pd.DataFrame()

    new = fetch(start)
    if new.empty:
        return not old.empty
    data = pd.concat([old, new], ignore_index=True) if not old.empty else new
    data = data.sort_values("date", kind="stable").drop_duplicates("date")
    ensure_dir(path.parent)
    data.to_parquet(path, index=False)
    return True
