"""场内 ETF 日线采集: akshare fund_etf_hist_em, 前复权, 增量更新, parquet 按ETF代码缓存。

ETF 全程用原始6位代码(不做 SH/SZ 转换), 存独立目录 data/etf/<code>.parquet,
与个股 data/raw/ 解耦, 且不走 qlib(趋势/动量只需 OHLCV)。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import akshare as ak
import pandas as pd
from tqdm import tqdm

from common import setup_logger, load_config, resolve_data_path
from collector.daily_bars import normalize_bars, update_bars

log = setup_logger("collector.etf")

_POOL_GROUPS = ("broad", "sector", "seasonal")


def _fetch_sina_index(index_code: str, start: str, end: str,
                      max_retries: int = 3, sleep: float = 0.3) -> pd.DataFrame:
    """用新浪指数日线作为 ETF 代理，返回指数点位。"""
    for attempt in range(1, max_retries + 1):
        try:
            df = ak.stock_zh_index_daily(symbol=index_code)
            df = normalize_bars(df)
            if not df.empty:
                df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
                time.sleep(sleep)
                return df.reset_index(drop=True)
            break
        except Exception as e:
            log.debug(f"{index_code}(新浪指数) 第{attempt}次失败: {e}")
            time.sleep(sleep * attempt)
    return pd.DataFrame()


def fetch_etf(code: str, start: str, end: str, adjust: str = "qfq",
              max_retries: int = 3, sleep: float = 0.3,
              index_code: Optional[str] = None) -> pd.DataFrame:
    """拉取单只 ETF/指数日线, 返回标准化 DataFrame。code: 原始6位(如 510300)。

    数据源优先级: 有 index_code 时用新浪指数源; 否则东财
    fund_etf_hist_em(黄金/行业, 易限流)。新浪失败时回退东财。
    """
    code = str(code).strip().zfill(6)
    if index_code:                      # 优先新浪指数源(宽基ETF的稳定通道)
        df = _fetch_sina_index(index_code, start, end, max_retries, sleep)
        if not df.empty:
            return df
        log.info(f"{code} 新浪指数({index_code})失败, 回退东财")
    # 东财 fund_etf_hist_em(行业/黄金 或 新浪失败时)
    adjust = adjust or ""
    for attempt in range(1, max_retries + 1):
        try:
            df = ak.fund_etf_hist_em(
                symbol=code, period="daily",
                start_date=start.replace("-", ""), end_date=end.replace("-", ""),
                adjust=adjust,
            )
            df = normalize_bars(df)
            if not df.empty:
                time.sleep(sleep)
                return df
            break  # 空结果不重试(代码错/退市)
        except Exception as e:
            # 限流类(ConnectionError/RemoteDisconnected/超时) → 长退避等东财恢复; 其他异常短退避
            msg = repr(e).lower()
            throttled = any(k in msg for k in ("connection", "remote", "timeout", "timed out", "aborted", "reset"))
            wait = (3.0 if throttled else sleep) * (2 ** (attempt - 1))
            log.debug(f"{code}(ETF) 第{attempt}次失败({'限流,长等待' if throttled else '异常'} {wait:.0f}s): {e}")
            time.sleep(wait)
    log.warning(f"{code} 采集失败(新浪指数/东财 均失败)")
    return pd.DataFrame()


def update_one(code: str, etf_dir: Union[str, Path], start: str, end: str,
               adjust: str, max_retries: int, sleep: float,
               index_code: Optional[str] = None) -> bool:
    """增量更新单只 ETF: 读取已有 parquet, 仅拉最后日期之后的新数据。"""
    code = str(code).strip().zfill(6)
    path = resolve_data_path(etf_dir) / f"{code}.parquet"
    return update_bars(path, start, end, lambda since: fetch_etf(
        code, since, end, adjust, max_retries, sleep, index_code=index_code))


def _pool_items(pool: dict):
    for group in _POOL_GROUPS:
        yield from pool.get(group) or []


def load_etf_pool(cfg: dict) -> dict:
    """加载 ETF 标的池，统一各组代码格式。"""
    path = resolve_data_path(cfg.get("etf", {}).get("pool_file", "config/etf_pool.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"ETF 池不存在: {path}")
    pool = load_config(path)
    for item in _pool_items(pool):
        item["code"] = str(item["code"]).strip().zfill(6)
    return pool


def _pool_codes(pool: dict) -> List[str]:
    benchmark = str(pool.get("benchmark_etf") or "").strip()
    codes = [benchmark.zfill(6)] if benchmark else []
    codes.extend(item["code"] for item in _pool_items(pool))
    return list(dict.fromkeys(codes))


def update_all(cfg: dict, codes: Optional[List[str]] = None,
               end: Optional[str] = None) -> Tuple[int, List[str]]:
    """批量增量更新所有 ETF。返回 (成功数, 失败代码列表)。"""
    cc = cfg["collector"]
    etf_dir = cfg["paths"].get("etf_dir", "data/etf")
    start = cc["start_date"]
    end = end or pd.Timestamp.now().strftime("%Y-%m-%d")
    adjust = cc.get("adjust", "qfq")

    pool = load_etf_pool(cfg)
    if codes is None:
        codes = _pool_codes(pool)
    idx_map = {item["code"]: item["index"] for item in _pool_items(pool) if item.get("index")}

    ok, failed = 0, []
    for code in tqdm(codes, desc="采集ETF"):
        try:
            if update_one(code, etf_dir, start, end, adjust,
                          cc["max_retries"], cc["request_sleep"],
                          index_code=idx_map.get(code)):
                ok += 1
            else:
                failed.append(code)
        except Exception as e:
            log.warning(f"{code} 更新异常: {e}")
            failed.append(code)
        time.sleep(cc.get("request_sleep", 0.8))  # 每只间隔, 避免连续请求触发东财限流
    log.info(f"ETF 采集完成: {ok}/{len(codes)} 成功, 失败 {failed}")
    return ok, failed
