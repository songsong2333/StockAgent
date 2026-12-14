"""组合专用场内行情。以复权 OHLC 计算收益，以未复权 raw_open、raw_close 计算份额和估值。

专用目录下每个品种用 <代码>.parquet 或 <代码>.csv。手工导入时请用 basis、source
常量列或 Parquet attrs 标明价格口径和来源。无口径信息时标 unknown，不推断复权方式。
仅在联网刷新 ETF 时交叉核对有价格振幅却零成交的日线，tencent_lots 记录补量所用的手数。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests

_OHLC = ["open", "high", "low", "close"]
_ETF_PREFIXES = ("5", "15", "16")
_SOURCE = "sina:klc_kl.js+hfq.js"


def _code(value: str) -> str:
    code = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,6}", code):
        raise ValueError(f"无效证券代码 {value!r}")
    return code.zfill(6)


def _download(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """与 AkShare 的 fund_etf_hist_sina 同源，显式限制超时。只执行本地的解码程序。"""
    import py_mini_racer
    from akshare.stock.cons import hk_js_decode

    base = f"https://finance.sina.com.cn/realstock/company/{symbol}/"
    response = requests.get(base + "hisdata_klc2/klc_kl.js", timeout=12)
    response.raise_for_status()
    packed = json.JSONDecoder().raw_decode(response.text.split("=", 1)[1].lstrip())[0]
    decoder = py_mini_racer.MiniRacer()
    decoder.eval(hk_js_decode)
    raw = pd.DataFrame(decoder.call("d", packed))
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None)

    response = requests.get(base + "hfq.js", timeout=12)
    response.raise_for_status()
    name, body = response.text.split("=", 1)
    if name.strip() != f"var {symbol}hfq":
        raise ValueError("复权文件标的与请求不符")
    factors = json.JSONDecoder().raw_decode(body.lstrip())[0]
    if not factors["data"] or len(factors["data"]) != int(factors["total"]):
        raise ValueError("复权因子缺失或不完整")
    return raw, pd.DataFrame(factors["data"])


def _validated(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    """剔除未知字段，拒绝异常日期、坏价格和多口径混合。"""
    # 先检查明确的代理标记，避免选列或重建 attrs 时丢失。价格很低也可能是指数代理。
    flags = [frame.attrs.get("is_proxy", False)]
    if "is_proxy" in frame:
        flags.extend(frame["is_proxy"].unique())
    if any(str(flag).strip().lower() not in {"false", "0", "0.0"} for flag in flags):
        raise ValueError(f"{code} 行情标记为指数代理或标记不明，不能模拟成交")
    attrs = {}
    for key, default in (("basis", "unknown"), ("source", "manual")):
        value = frame.attrs.get(key)
        if key in frame:
            if frame[key].isna().any() or frame[key].nunique() != 1:
                raise ValueError(f"{code} 的 {key} 列不唯一或缺失")
            value = frame[key].iloc[0]
        attrs[key] = str(value or default).strip() or default
    if "code" in frame and not frame["code"].map(_code).eq(code).all():
        raise ValueError(f"{code} 文件包含其他代码")
    if frame.empty or not {"date", *_OHLC}.issubset(frame):
        raise ValueError(f"{code} 无场内日线或缺少 date/OHLC")
    fields = _OHLC + [c for c in ("raw_open", "raw_close", "adj_factor", "split_ratio",
                                  "cash_dividend", "volume", "tencent_lots") if c in frame]
    out = frame[["date", *fields]].copy()
    dates = pd.to_datetime(out["date"].astype(str), errors="raise")
    if dates.dt.tz is not None or dates.isna().any() or dates.dt.normalize().duplicated().any():
        raise ValueError(f"{code} 日期缺失、重复或带时区")
    out["date"] = dates.dt.normalize()
    for field in fields:
        values = pd.to_numeric(out[field], errors="raise")
        if field in ("volume", "tencent_lots"):
            values = values.dropna()
        if values.isna().any() or not np.isfinite(values).all() or (values < 0).any() or (
                field not in ("volume", "cash_dividend") and (values == 0).any()):
            raise ValueError(f"{code} {field} 存在无效数值")
        out[field] = values
    if "tencent_lots" in out:
        lots = out.tencent_lots.dropna()
        if not lots.empty and (not code.startswith(_ETF_PREFIXES) or "volume" not in out
                               or not out.loc[lots.index, "volume"].eq(lots * 100).all()
                               or not (out.high.loc[lots.index] > out.low.loc[lots.index]).all()):
            raise ValueError(f"{code} 腾讯核验手数和行情不符")
    if ((out["high"] < out[["close", "open"]].max(axis=1)) |
            (out["low"] > out[["close", "open"]].min(axis=1))).any():
        raise ValueError(f"{code} 最高最低价与开收盘价矛盾")
    if code.startswith(_ETF_PREFIXES):
        if out.get("raw_close", out["close"]).max() > 200 or re.search(
                r"指数|index", attrs["source"] + attrs["basis"], flags=re.I):
            raise ValueError(f"{code} 疑似指数代理，需核对真实场内价格")
    if "adj_factor" in out:
        for field in ("open", "close"):
            if "raw_" + field in out and not np.allclose(
                    out[field], out["raw_" + field] * out["adj_factor"], atol=1e-6):
                raise ValueError(f"{code} 复权因子与原价不一致")
    out.attrs = attrs
    return out.sort_values("date", ignore_index=True)


def _adjust(raw: pd.DataFrame, factors: pd.DataFrame, code: str, start: pd.Timestamp,
            end: pd.Timestamp) -> pd.DataFrame:
    """只用行情日及此前生效的因子。ETF 假设在除息日开盘再投资，允许零碎份额。"""
    # 新浪总是返回上市至今全历史，仅对本次要写入的日期区间验证 OHLC。
    days = pd.to_datetime(raw["date"], errors="raise").dt.normalize()
    if days.isna().any():
        raise ValueError("行情日期缺失")
    raw = raw.loc[days.between(start, end)]
    if raw.empty:
        raise ValueError("指定期间无行情")
    bars = _validated(raw, code)
    events = factors.set_index(pd.to_datetime(factors["d"])).sort_index()
    if events.index.has_duplicates or events.index.hasnans:
        raise ValueError("复权事件日期重复或缺失")
    current = events.reindex(bars["date"], method="ffill").reset_index(drop=True)
    if code.startswith(_ETF_PREFIXES):
        shares = current["s"].astype(float)
        cash = current["u"].astype(float)
        if (not np.isfinite(shares).all() or (shares <= 0).any() or not np.isfinite(cash).all()
                or (cash < 0).any() or not current["f"].astype(float).eq(1).all()):
            raise ValueError("ETF 缺少有效拆分或分红因子")
        # s、u 分别是每份初始份额对应的累计份额、累计现金。先换算至除权前一份。
        prior = shares.shift(1, fill_value=shares.iloc[0])
        bars["split_ratio"] = shares / prior
        bars["cash_dividend"] = cash.diff().fillna(0) / prior
        bars["tencent_lots"] = np.nan
        factor = (bars["split_ratio"] + bars["cash_dividend"] / bars["open"]).cumprod()
        basis = "total_return"
    else:
        factor = current["f"].astype(float)
        if "prevclose" in raw:
            # 除权日若另有昨收参考价，校验两条价格链。容许行情报价取整和小额尾差。
            quote = pd.to_numeric(raw["prevclose"]).set_axis(pd.to_datetime(raw["date"]))
            reference = quote.reindex(bars["date"]).reset_index(drop=True)
            expected = (bars["close"] * factor).shift() / factor
            if (reference.sub(expected).abs() > .01 + .005 * reference).any():
                raise ValueError("股票复权因子与除权参考价不符")
        basis = "hfq"
    bars["raw_open"], bars["raw_close"] = bars["open"], bars["close"]
    bars["adj_factor"] = factor
    bars[_OHLC] = bars[_OHLC].mul(factor, axis=0)
    bars.attrs = {"source": _SOURCE, "basis": basis}
    if code.startswith(_ETF_PREFIXES) and bars["close"].pct_change(fill_method=None).abs().gt(.35).any():
        raise ValueError("ETF 复权后仍有异常跳变，需核对折算事件")
    return _validated(bars, code)


def load_prices(directory: Path, codes: list[str]) -> dict[str, pd.DataFrame]:
    """未采集的代码跳过。文件损坏或 CSV 与 Parquet 重名时拒绝静默降级。"""
    result = {}
    for code in dict.fromkeys(map(_code, codes)):
        path = Path(directory) / f"{code}.parquet"
        csv = path.with_suffix(".csv")
        if csv.exists() and path.exists():
            raise ValueError(f"{code} 存在两份行情，请只保留 CSV 或 Parquet")
        if path.exists():
            frame = pd.read_parquet(path)
        elif csv.exists():
            frame = pd.read_csv(csv, dtype={"code": str})
        else:
            continue
        result[code] = _validated(frame, code)
    return result


def _tencent_daily(symbol, year):
    """腾讯不复权日线。按年查询，避免单次跨越 500 根上限。"""
    response = requests.get(
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
        params={"param": f"{symbol},day,{year}-01-01,{year}-12-31,500,"}, timeout=12)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 0:
        raise ValueError(f"{symbol} 腾讯行情请求失败")
    rows = payload["data"][symbol]["day"]
    columns = ["date", "open", "close", "high", "low", "lots"]
    frame = pd.DataFrame([row[:6] for row in rows], columns=columns)
    return frame.set_index("date", verify_integrity=True).astype(float)


def _verify_etf_volume(symbol, bars, existing):
    """只修正新浪量为零且有日内振幅的矛盾记录，任意一日核验失败则整只不写入。"""
    if "volume" not in bars:
        return
    suspect = bars.volume.eq(0) & bars.high.gt(bars.low)
    if not suspect.any():
        return

    def raw_prices(row):
        return [row.raw_open, row.high / row.adj_factor, row.low / row.adj_factor, row.raw_close]

    cached = {}
    if existing is not None and "tencent_lots" in existing:
        cached = {row.date: row for row in existing.dropna(subset=["tencent_lots"]).itertuples()}
    years = {}
    for row in bars.loc[suspect].itertuples():
        day = row.date
        prior = cached.get(day)
        raw = raw_prices(row)
        if prior is not None and np.allclose(raw, raw_prices(prior), rtol=0, atol=1e-9):
            lots = prior.tencent_lots
        else:
            if day.year not in years:
                years[day.year] = _tencent_daily(symbol, day.year)
            quotes = years[day.year]
            key = str(day.date())
            if key not in quotes.index or not np.allclose(raw, quotes.loc[key, _OHLC], rtol=0, atol=1e-9):
                raise ValueError(f"{symbol} {key} 腾讯缺少同日行情或原价 OHLC 不符")
            lots = quotes.at[key, "lots"]
        if not np.isfinite(lots * 100) or lots <= 0:
            raise ValueError(f"{symbol} {day.date()} 腾讯成交量无效")
        bars.at[row.Index, "tencent_lots"] = lots
        bars.at[row.Index, "volume"] = lots * 100


def _save(path: Path, bars: pd.DataFrame) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        bars.to_parquet(staging, index=False)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def refresh_prices(directory: Path, etfs: list[str], stocks: list[str],
                   start: str, end: str) -> dict:
    """每次完整重算复权，在检查历史日期覆盖后按品种原子替换专用缓存。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError("行情日期范围无效")
    etfs, stocks = list(map(_code, etfs)), list(map(_code, stocks))
    if not all(c.startswith(_ETF_PREFIXES) for c in etfs) or not all(
            c.startswith(("0", "3", "6")) for c in stocks):
        raise ValueError("请输入沪深 ETF 和 A 股的正确代码")
    updated, failed = {}, {}
    for code in dict.fromkeys(etfs + stocks):
        try:
            path = directory / f"{code}.parquet"
            existing = load_prices(directory, [code]).get(code)
            lo, hi = start, end
            if existing is not None:
                if path.with_suffix(".csv").exists() or existing.attrs["source"] != _SOURCE:
                    raise ValueError("保留手工导入行情，不覆盖")
                lo, hi = min(lo, existing["date"].min()), max(hi, existing["date"].max())
            symbol = ("sh" if code.startswith(("5", "6")) else "sz") + code
            raw, factors = _download(symbol)
            bars = _adjust(raw, factors, code, lo, hi)
            if existing is not None and not existing["date"].isin(bars["date"]).all():
                raise ValueError("行情缺少已缓存的交易日，保留原文件")
            if code in etfs:
                _verify_etf_volume(symbol, bars, existing)
            _save(path, bars)
            updated[code] = dict(bars.attrs, rows=len(bars), start=str(bars.date.min().date()),
                                 end=str(bars.date.max().date()))
        except Exception as exc:
            failed[code] = f"{type(exc).__name__}: {str(exc)[:180]}"
    return {"ok": not failed, "updated": updated, "failed": failed}
