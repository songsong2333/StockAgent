"""A 股年报合并口径的经营现金流、净利润和归母净利润，单位均为人民币元。

东财 F10 利润表和现金流量表分别保留公告日和更新日。两表均可得后，
从 published 的次日才允许使用该版本。现金流量表附注的净利润只用于校验。
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests

from collector.value_fundamentals import _code, _dates

KEY = ["code", "period", "published"]
METRICS = ["operating_cash", "net_profit", "parent_profit"]
COLUMNS = [*KEY, *METRICS, "source"]
SOURCE = "eastmoney:RPT_F10_FINANCE_GINCOME+GCASHFLOW（合并报表，人民币元，最新版本回填）"
WARNING = ("仅有查询时可见的合并报表版本，首次披露和中间更正可能缺失。"
           "取两表公告日和更新日的最晚日期，次日起使用。")
_FIELDS = {
    "GINCOME": ["NETPROFIT", "PARENT_NETPROFIT", "MINORITY_INTEREST"],
    "GCASHFLOW": ["NETCASH_OPERATE", "NETPROFIT"],
}
_COMMON = ["SECURITY_CODE", "REPORT_DATE", "REPORT_TYPE", "NOTICE_DATE", "UPDATE_DATE", "CURRENCY"]


def _statement(table: str, year: int, codes: list[str]) -> pd.DataFrame:
    columns = _COMMON + _FIELDS[table]
    rows = []
    for i in range(0, len(codes), 60):
        batch = codes[i:i + 60]
        symbols = ",".join(f'"{code}"' for code in batch)
        params = {
            "reportName": f"RPT_F10_FINANCE_{table}", "columns": ",".join(columns),
            "pageSize": 100, "pageNumber": 1, "source": "HSF10", "client": "PC",
            "filter": f"(SECURITY_CODE in ({symbols}))(REPORT_DATE='{year}-12-31')",
        }
        response = requests.get("https://datacenter.eastmoney.com/securities/api/data/v1/get",
                                params=params, timeout=(5, 20))
        response.raise_for_status()
        payload = response.json()
        result = payload.get("result")
        if not payload.get("success") or not result or result.get("pages") != 1:
            raise ValueError(f"{table} 请求失败或返回不完整")
        for row in result["data"]:
            if not set(columns).issubset(row) or row["SECURITY_CODE"] not in batch:
                raise ValueError(f"{table} 缺少字段或标的与请求不符")
            rows.append(row)
    if not rows:
        raise ValueError(f"{table} 未返回年报")
    frame = pd.DataFrame(rows, columns=columns).drop_duplicates()
    if (not frame.REPORT_TYPE.eq("年报").all() or not frame.CURRENCY.eq("CNY").all()
            or not _dates(frame.REPORT_DATE).eq(pd.Timestamp(year, 12, 31)).all()):
        raise ValueError(f"{table} 年度、报表类型或人民币币种不符")
    return frame.set_index("SECURITY_CODE", verify_integrity=True)


def _fetch_year(year: int, codes: list[str]) -> tuple[pd.DataFrame, dict]:
    income = _statement("GINCOME", year, codes)
    cash = _statement("GCASHFLOW", year, codes)
    period = pd.Timestamp(year, 12, 31)
    records, rejected = [], {}
    dates = pd.concat([_dates(frame[field]) for frame in (income, cash)
                       for field in ("NOTICE_DATE", "UPDATE_DATE")], axis=1)
    for code in codes:
        if code not in income.index or code not in cash.index:
            continue
        days = dates.loc[code]
        if days.isna().any() or (days <= period).any():
            rejected[code] = "缺少可靠公告日或更新日"
            continue
        a, b = income.loc[code], cash.loc[code]
        # F10 返回数值型人民币元。拒绝缺失、无穷以及带有单位后缀的字符串。
        amounts = [b.NETCASH_OPERATE, a.NETPROFIT, a.PARENT_NETPROFIT]
        checks = [v for v in (a.MINORITY_INTEREST, b.NETPROFIT) if pd.notna(v)]
        if not all(pd.api.types.is_number(v) and not isinstance(v, bool) and np.isfinite(v)
                   for v in amounts + checks):
            rejected[code] = "金额缺失或单位不明"
            continue
        if (pd.notna(a.MINORITY_INTEREST) and
                abs(a.NETPROFIT - a.PARENT_NETPROFIT - a.MINORITY_INTEREST) > .02):
            rejected[code] = "利润归属合计不符"
            continue
        if pd.notna(b.NETPROFIT) and abs(a.NETPROFIT - b.NETPROFIT) > .02:
            rejected[code] = "现金流量表附注与利润表的净利润冲突"
            continue
        records.append([code, period, days.max(), *amounts, SOURCE])
    return pd.DataFrame(records, columns=COLUMNS), rejected


def _merge(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=COLUMNS).astype(
            {"period": "datetime64[ns]", "published": "datetime64[ns]", **dict.fromkeys(METRICS, float)})
    data = pd.concat(frames, ignore_index=True)[COLUMNS]
    if (not data.code.str.fullmatch(r"[0-9]{6}", na=False).all()
            or not data.period.dt.is_year_end.all() or not (data.published > data.period).all()
            or not np.isfinite(data[METRICS].to_numpy(float)).all()):
        raise ValueError("合并年报缓存包含无效代码、日期或金额")
    data = data.drop_duplicates(KEY + METRICS)
    duplicates = data.duplicated(KEY)
    if duplicates.any():
        conflict = data.loc[duplicates].iloc[0]
        raise ValueError(f"{conflict.code} {conflict.period.year} 年报在 "
                         f"{conflict.published.date()} 的金额冲突，请核对更正日期")
    return data.sort_values(KEY, ignore_index=True)


def load_totals(directory: Path) -> pd.DataFrame:
    """读取所有版本。调用方先筛选 published < 决策日，再取每个年度最后可用版本。"""
    return _merge([pd.read_parquet(p, columns=COLUMNS)
                   for p in sorted(Path(directory).glob("totals-????.parquet"))])


def refresh_totals(directory: Path, years: list[int], codes: list[str]) -> dict:
    """按年更新。无可靠日期或两表不一致时拒收相应记录。网络、跨版本冲突等失败时保留旧文件。"""
    codes = list(dict.fromkeys(_code(code) for code in codes))
    if not codes or not years:
        raise ValueError("请指定股票和年报年份")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    failed, missing, rejected, rows = {}, {}, {}, 0
    years = sorted(set(map(int, years)))
    for year in years:
        path = root / f"totals-{year}.parquet"
        try:
            new, invalid = _fetch_year(year, codes)
            if invalid:
                rejected[str(year)] = invalid
            absent = sorted(set(codes) - set(new.code))
            if absent:
                missing[str(year)] = absent
            frames = [pd.read_parquet(path, columns=COLUMNS)] if path.exists() else []
            if frames:
                stale = sorted(set(frames[0].code) & set(absent))
                if stale:
                    raise ValueError("本次未重新核实原有记录，保留旧缓存 " + "、".join(stale))
            if new.empty:
                raise ValueError("没有可靠的年报总额")
            data = _merge([*frames, new])
            with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                data.to_parquet(staged, index=False)
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
            rows += len(new)
        except Exception as exc:
            failed[str(year)] = str(exc)
    status = dict(ok=not failed and not missing, rows=rows, failed=failed, missing=missing,
                  rejected=rejected, warning=WARNING)
    # 简报可能因采集失败而停止生成，独立保存核验结论，列明请求范围与仅有旧缓存的年份。
    audit = dict(**status, years=years, codes=codes, source=SOURCE,
                 checked_at=pd.Timestamp.now(tz="Asia/Shanghai").isoformat())
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as tmp:
        json.dump(audit, tmp, ensure_ascii=False, indent=2)
    Path(tmp.name).replace(root / "totals-audit.json")
    return status
