"""日线行情采集: 前复权 OHLCV, 增量更新, parquet 按股票缓存。

双数据源:
  - 主: ak.stock_zh_a_daily (新浪源, 稳定不易限流)
  - 备: ak.stock_zh_a_hist  (东方财富源, 字段更全但易限流)
统一输出英文列: date open high low close volume amount turnover
"""
from __future__ import annotations

import time
from typing import List, Optional

import akshare as ak
import pandas as pd
from tqdm import tqdm

from common import setup_logger, to_qlib_code, to_raw_code, resolve_data_path
from collector.daily_bars import normalize_bars, update_bars

log = setup_logger("collector.daily")


def fetch_daily(code: str, start: str, end: str, adjust: str = "qfq",
                max_retries: int = 3, sleep: float = 0.3) -> pd.DataFrame:
    """拉取单只股票日线, 返回标准化 DataFrame。

    code: qlib 代码 (SZ000001) 或 6位代码。先试新浪源, 失败再试东财源。
    """
    symbol = str(code).strip()
    if not symbol.startswith(("SH", "SZ", "BJ")):
        symbol = to_qlib_code(symbol)
    params = dict(start_date=start.replace("-", ""), end_date=end.replace("-", ""),
                  adjust=adjust or "")
    sources = (
        ("新浪", lambda: ak.stock_zh_a_daily(symbol=symbol.lower(), **params)),
        ("东财", lambda: ak.stock_zh_a_hist(symbol=to_raw_code(symbol), period="daily", **params)),
    )
    for name, fetch in sources:
        for attempt in range(1, max_retries + 1):
            try:
                df = normalize_bars(fetch())
                if df.empty:
                    break  # 空结果直接切换数据源
                time.sleep(sleep)
                return df
            except Exception as e:
                log.debug(f"{symbol}({name}) 第{attempt}次失败: {e}")
                time.sleep(sleep * 2 ** attempt)
    log.warning(f"{code} 采集失败(新浪+东财)")
    return pd.DataFrame()


def update_one(qlib_code: str, raw_dir: str, start: str, end: str,
               adjust: str, max_retries: int, sleep: float) -> bool:
    """增量更新单只股票: 读取已有 parquet, 仅拉取最后日期之后的新数据。"""
    path = resolve_data_path(raw_dir) / f"{qlib_code}.parquet"
    return update_bars(path, start, end, lambda since: fetch_daily(
        qlib_code, since, end, adjust, max_retries, sleep))


def update_all(cfg: dict, codes: Optional[List[str]] = None, end: Optional[str] = None) -> int:
    """批量增量更新所有股票。返回成功更新数量。"""
    cc = cfg["collector"]
    raw_dir = cfg["paths"]["raw_dir"]
    start = cc["start_date"]
    end = end or pd.Timestamp.now().strftime("%Y-%m-%d")
    adjust = cc.get("adjust", "qfq")

    if codes is None:
        from collector.stock_pool import get_pool_codes
        codes = get_pool_codes(cfg)

    ok = 0
    for code in tqdm(codes, desc="采集日线"):
        try:
            if update_one(code, raw_dir, start, end, adjust, cc["max_retries"], cc["request_sleep"]):
                ok += 1
        except Exception as e:
            log.warning(f"{code} 更新异常: {e}")
    log.info(f"采集完成: {ok}/{len(codes)} 只成功")
    return ok
