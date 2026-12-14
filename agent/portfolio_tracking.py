"""前瞻观察只接受运行当时首次记录的收盘目标，不能用历史回放补录。"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from agent.portfolio_ledger import settle_forward


def _snapshot(directory: Path, day: str, entry: dict):
    """先写完再原子创建。不覆盖并发任务已记录的同日目标。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{day}.json"
    tmp = NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(entry, tmp, ensure_ascii=False, allow_nan=False)
        os.link(tmp.name, path)
    except FileExistsError:
        pass
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _recorded_at(row):
    seen = pd.Timestamp(row["recorded"])
    if seen.tzinfo is not None:
        seen = seen.tz_convert("Asia/Shanghai").tz_localize(None)
    if pd.isna(seen) or seen < pd.Timestamp(row["as_of"]) + pd.Timedelta(hours=16):
        raise ValueError("前瞻记录早于行情日 16 点收盘数据截止时间")
    return seen


def _effective_day(row, days, codes):
    """最早在记录日之后的首个交易日开盘成交。缺少记录日行情时不提前入账。"""
    seen = _recorded_at(row)
    for key in ("baseline", "adaptive"):
        weights = row[key]
        if (set(weights) != codes or not all(math.isfinite(w) and w >= 0 for w in weights.values())
                or sum(weights.values()) > 1.00000001):
            raise ValueError("前瞻标的或目标权重无效")
    # 周末可直接归入此前周五。若尚不清楚中间有哪些交易日，等行情补齐后再定位。
    if seen.normalize() > days[-1] and len(pd.bdate_range(days[-1] + pd.Timedelta(days=1), seen.normalize())):
        return None
    return days[days.searchsorted(seen.normalize(), side="right") - 1]


def tracking_version(cfg, stocks):
    identity = json.dumps([cfg, stocks, "portfolio-v1"], sort_keys=True, default=str)
    return hashlib.sha256(identity.encode()).hexdigest()[:12]


def review_forward(summary, cfg, stocks):
    """前瞻检验独立于历史回测。短期只检查回撤，不用年化外推作结论。"""
    result = {}
    for key in ("baseline", "adaptive"):
        metrics = summary.get(key)
        if summary.get("pending_reason") or summary.get("conflict"):
            result[key] = "结算或信号有待核对"
        elif not metrics:
            result[key] = "等待首个后续交易日"
        elif -metrics["max_dd"] > cfg["max_drawdown"]:
            result[key] = "前瞻回撤已超过研究门槛"
        elif not metrics["full_year"]:
            result[key] = "前瞻未满一年"
        elif summary["carried_sessions"]:
            result[key] = "存在未留档交易日，仅评价延续旧目标的模拟表现"
        elif any(not set(metrics["traded_codes"]).intersection(pool)
                 for pool in (stocks, cfg["value"]["dividend"], cfg["swing"]["etfs"])):
            result[key] = "缺少个股、红利或波段成交证据"
        elif metrics["cagr"] >= cfg["target_cagr"]:
            result[key] = "前瞻模拟通过收益和回撤门槛"
        else:
            result[key] = "前瞻模拟年化未达目标"
    return result


def observe(root, cfg, bars, stocks, result, now):
    """仅使用已锁定的信号，未运行日延续上次指令。新参数和股票池分开记账。"""
    report, _, _, fixed, _, adaptive = result
    version = tracking_version(cfg, stocks)
    folder = root / "forward" / version
    stamp = report["as_of"]
    days, codes = fixed.index, set(fixed)
    if (days.empty or not days.equals(adaptive.index) or stamp != str(days[-1].date())
            or not days.is_unique or not days.is_monotonic_increasing):
        raise ValueError("前瞻目标与报告日期不一致")
    entry = dict(as_of=stamp, recorded=str(now), baseline=fixed.iloc[-1].to_dict(),
                 adaptive=adaptive.iloc[-1].to_dict())
    if not report["problems"]:
        _effective_day(entry, days, codes)

    pending_reason = "数据或研究证据不足，暂停新增结算" if report["problems"] else ""
    paths = sorted(folder.glob("????-??-??.json"))
    if paths and paths[-1].stem > stamp:
        raise ValueError("行情早于已有前瞻记录，拒绝回退最新结算日")
    if not pending_reason:
        _snapshot(folder, stamp, entry)
        if not paths or paths[-1].stem != stamp:
            paths.append(folder / f"{stamp}.json")

    quarter_starts = set(days[~days.to_period("Q").duplicated()])
    rebalance_dates = set()
    recorded = {}
    conflict = False
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        as_of = pd.Timestamp(row["as_of"])
        if path.stem != row["as_of"] or as_of not in days:
            raise ValueError(f"前瞻记录与行情日历不一致 {path.name}")
        if row["as_of"] == stamp:
            conflict = any(row[k] != entry[k] for k in ("adaptive", "baseline"))
        effective = _effective_day(row, days, codes)
        if effective is None:
            pending_reason = "等待覆盖记录时间的交易日历，不回填历史成交"
            continue
        # 季度首日目标即使未变更也要调仓。未记录的季度不补单，晚到的信号推迟生效。
        if as_of in quarter_starts:
            rebalance_dates.add(effective)
        recorded[effective] = row

    dates = days[days >= min(recorded)] if recorded else days[:0]
    summary = settle_forward(folder, cfg, bars, stocks, dates, recorded, rebalance_dates, pending_reason)
    summary.update(version=version, observations=len(paths), conflict=conflict)
    # 每个已结算日开盘只能使用前一收盘决策，末日目标尚未执行。
    summary["carried_sessions"] = sum(d not in recorded for d in dates[:summary["locked_sessions"]])
    if "max_drawdown" in cfg and "target_cagr" in cfg:
        summary["review"] = review_forward(summary, cfg, stocks)
    if not recorded:
        summary["status"] = "本次未产生可结算的前瞻记录"
    elif not summary["locked_sessions"]:
        summary["status"] = "等待新的交易日验证首次信号"
    else:
        summary["status"] = "仅统计首次留档后的模拟成交，未留档日延续上次目标"
    return summary
