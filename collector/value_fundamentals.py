"""可追溯的 A 股年报缓存。决策日只允许使用 published < 决策日的版本。

目录下的任意 UTF-8 CSV 可提供 COLUMNS 列，source 可省略。period 为 12 月 31 日，
published 为该版本实际可用日，金额按元/股，roe 按小数（或带 %）。中文列名
“净资产收益率”按百分数解读。每次更正需另加一行并标明更正日期。
"""
from __future__ import annotations

import re
import tempfile
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

KEY = ["code", "period", "published"]
METRICS = ["eps", "bps", "roe", "ocfps"]
COLUMNS = [*KEY, *METRICS, "source"]
WARNING = ("东方财富回填仅有查询时可见的年报版本，按公告日和更新日较晚者的次日启用。"
           "历史首次披露值及中间更正可能缺失，不等同于完整历史快照。")
_ALIASES = {
    "股票代码": "code", "报告期": "period", "公告日期": "published", "最新公告日期": "updated",
    "更新日期": "updated", "每股收益": "eps", "每股净资产": "bps", "净资产收益率": "roe",
    "每股经营现金流量": "ocfps", "来源": "source",
}
_EM = {
    "SECURITY_CODE": "code", "REPORTDATE": "period", "NOTICE_DATE": "published",
    "UPDATE_DATE": "updated", "BASIC_EPS": "eps", "BPS": "bps",
    "WEIGHTAVG_ROE": "roe", "MGJYXJJE": "ocfps",
}


def _code(value) -> str:
    text = str(value).strip().upper()
    match = re.fullmatch(r"(?:SH|SZ|BJ)?([0-9]{1,6})(?:\.0|\.(?:SH|SZ|BJ))?", text)
    if not match:
        raise ValueError(f"股票代码无效 {value!r}")
    return match[1].zfill(6)


def _number(value, *, percent=False):
    text = unicodedata.normalize("NFKC", str(value)).replace(",", "").replace("−", "-").strip()
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    scale = 0.01 if percent or text.endswith("%") else 1.0
    text = text.removesuffix("%").removesuffix("元/股").removesuffix("元")
    if text.endswith(("万", "亿")):
        scale *= 1e4 if text[-1] == "万" else 1e8
        text = text[:-1]
    try:
        return float(text) * scale
    except ValueError:
        return np.nan


def _dates(values):
    text = values.astype("string").str.strip()
    text = text.str.replace(r"^(\d{4})年(\d{1,2})月(\d{1,2})日$", r"\1-\2-\3", regex=True)
    # 只接受完整的年月日，避免解析器为残缺日期猜测月份、日期或年份。
    full = text.str.match(r"^\d{4}(?:\d{4}|[-/]\d{1,2}[-/]\d{1,2})(?:[ T]\d\d:\d\d(:\d\d)?)?$")
    return pd.to_datetime(text.where(full), errors="coerce", format="mixed").dt.normalize()


def _normalize(raw: pd.DataFrame, source: str, *, em=False) -> pd.DataFrame:
    percent = em or "净资产收益率" in raw
    df = raw.rename(columns=_EM if em else _ALIASES).copy()
    if "published" not in df and "updated" in df:
        df = df.rename(columns={"updated": "published"})
    missing = set(KEY + METRICS) - set(df)
    if missing or df.columns.has_duplicates:
        raise ValueError(f"{source} 年报列重复或缺少 {sorted(missing)}")
    df["code"] = df["code"].map(_code)
    df["period"] = _dates(df["period"])
    published = _dates(df["published"])
    if "updated" in df:
        updated = _dates(df["updated"])
        invalid = ((df["updated"].notna() & updated.isna())
                   | (df["published"].notna() & published.isna()))
        published = pd.concat([published, updated], axis=1).max(axis=1).mask(invalid)
    df["published"] = published
    for col in METRICS:
        df[col] = df[col].map(lambda v: _number(v, percent=percent and col == "roe"))
    if "source" not in df:
        df["source"] = source
    else:
        df["source"] = df["source"].astype("string").str.strip().replace("", pd.NA).fillna(source)

    valid = (df["period"].dt.is_year_end & (df["published"] > df["period"])
             & np.isfinite(df[METRICS].astype(float)).all(axis=1))
    if not valid.all():
        warnings.warn(f"{source} 跳过 {(~valid).sum()} 行非年报、日期无效或关键指标缺失的数据", stacklevel=2)
    return df.loc[valid, COLUMNS]


def _combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=COLUMNS).astype(
            {"period": "datetime64[ns]", "published": "datetime64[ns]", **dict.fromkeys(METRICS, float)})
    df = pd.concat(frames, ignore_index=True).drop_duplicates(KEY + METRICS)
    if df.duplicated(KEY).any():
        raise ValueError("同一代码、报告期和披露日存在冲突数值，请核对原始公告及更正日期")
    return df.sort_values(KEY, ignore_index=True)


def load_reports(directory: Path) -> pd.DataFrame:
    """加载全部年报版本，调用方须先截断 published 再按代码和报告期取最近版本。"""
    root = Path(directory)
    frames = [pd.read_parquet(path, columns=COLUMNS) for path in sorted(root.glob("annual-????.parquet"))]
    for path in sorted(root.glob("*.csv")):
        raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        frames.append(_normalize(raw, f"manual:{path.name}"))
    return _combine(frames)


def _fetch_year(year: int, codes: list[str]) -> pd.DataFrame:
    # 与 akshare.stock_yjbb_em 同源。直接按字段名取数，保留其输出中未同时提供的两个日期。
    rows = []
    for start in range(0, len(codes), 60):
        batch = codes[start:start + 60]
        symbols = ",".join(f'"{code}"' for code in batch)
        params = {
            "reportName": "RPT_LICO_FN_CPD", "columns": ",".join(_EM),
            "pageSize": 100, "pageNumber": 1,
            "filter": f"(REPORTDATE='{year}-12-31')(SECURITY_CODE in ({symbols}))",
        }
        response = requests.get("https://datacenter-web.eastmoney.com/api/data/v1/get",
                                params=params, timeout=(5, 20))
        response.raise_for_status()
        payload = response.json()
        result = payload.get("result")
        if not payload.get("success") or not result or result["pages"] != 1:
            raise ValueError(f"{year} 年报无数据或返回不完整")
        rows.extend(result["data"])
    raw = pd.DataFrame(rows)
    if set(_EM) - set(raw):
        raise ValueError(f"{year} 年报接口字段缺失")
    data = _normalize(raw, "eastmoney:RPT_LICO_FN_CPD（最新版本回填）", em=True)
    if data.empty or not data["period"].dt.year.eq(year).all() or not data["code"].isin(codes).all():
        raise ValueError(f"{year} 没有有效年报或返回了错误的年份、代码")
    return data


def refresh_reports(directory: Path, years: list[int], codes: list[str]) -> dict:
    """按年份原子更新缓存。只请求指定股票，保留旧版本及其他股票，返回本次覆盖和失败信息。"""
    codes = list(dict.fromkeys(_code(c) for c in codes))
    if not codes or not years:
        raise ValueError("请提供年报年份和股票代码")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    failed, missing, rows = {}, {}, 0
    for year in sorted(set(map(int, years))):
        path = root / f"annual-{year}.parquet"
        try:
            new = _fetch_year(year, codes)
            frames = [pd.read_parquet(path, columns=COLUMNS), new] if path.exists() else [new]
            merged = _combine(frames)
            with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                merged.to_parquet(staged, index=False)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
            rows += len(new)
            absent = sorted(set(codes) - set(new["code"]))
            if absent:
                missing[str(year)] = absent
        except Exception as exc:
            failed[str(year)] = str(exc)
    return {"ok": not failed and not missing, "rows": rows, "failed": failed,
            "missing": missing, "warning": WARNING}
