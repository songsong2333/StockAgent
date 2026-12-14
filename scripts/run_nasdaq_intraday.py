"""采集纳指 ETF 盘中快照，向标准输出写入本地简报。

--dry-run 仅预览；配合 --skip-collect 使用缓存，可指定 --snapshot-file、--asof 回放。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, time as dtime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import load_config, setup_logger

log = setup_logger("scripts.run_nasdaq_intraday")


def parse_args():
    p = argparse.ArgumentParser(description="纳指盘中指令任务")
    p.add_argument("--skip-collect", action="store_true", help="用本地实时快照，不联网采集")
    p.add_argument("--no-agent", action="store_true", help="盘中入口不运行 agent，兼容离线渲染参数")
    p.add_argument("--snapshot-file", help="离线快照 parquet 路径，默认 realtime.parquet")
    p.add_argument("--asof", help="离线回放已有快照时点，默认最新")
    p.add_argument("--dry-run", action="store_true", help="预览，不写审计、快照、意图或账本")
    p.add_argument("--force", action="store_true", help="忽略交易日/时段判断")
    p.add_argument("--no-save", action="store_true", help="不落实时快照(测试用)")
    return p.parse_args()


def in_window(now: datetime = None) -> bool:
    """A股连续竞价: 9:30-11:30 / 13:00-15:00。调度在 9:35 起, 所以下界放宽到 9:30。"""
    t = (now or datetime.now()).time()
    return (dtime(9, 30) <= t <= dtime(11, 30)) or (dtime(13, 0) <= t <= dtime(15, 0))


def is_trade_day(d: str) -> bool:
    try:
        from collector.aux_collector import is_trade_date
        return bool(is_trade_date(d))
    except Exception as e:
        log.warning(f"交易日判断失败({e}), 退化为仅排除周末")
        return datetime.strptime(d, "%Y-%m-%d").weekday() < 5


def main() -> int:
    a = parse_args()
    cfg = load_config()
    if a.dry_run:
        cfg = {**cfg, "_preview": True}
    now = datetime.now()

    if not cfg.get("nasdaq", {}).get("intraday", {}).get("enabled", True):
        log.info("盘中指令未启用 (nasdaq.intraday.enabled=false)")
        return 0
    if not a.force and not (a.dry_run and a.skip_collect):
        if not is_trade_day(now.strftime("%Y-%m-%d")):
            log.info(f"{now:%Y-%m-%d} 非交易日, 跳过")
            return 0
        if not in_window(now):
            log.info(f"{now:%H:%M} 不在 A股交易时段, 跳过")
            return 0

    # 1. 实时快照(含公平净值/溢价/期指), 落盘供后续 IC 校验
    from collector.nasdaq_realtime import snapshot as rt_snapshot
    if a.skip_collect:
        import pandas as pd
        from collector.nasdaq_realtime import load_realtime
        history = pd.read_parquet(a.snapshot_file) if a.snapshot_file else load_realtime(cfg)
        if history.empty:
            return collection_failure(cfg, ["没有本地实时快照"], now, a.dry_run)
        history["ts"] = pd.to_datetime(history["ts"])
        ts = pd.Timestamp(a.asof) if a.asof else history["ts"].max()
        rows = history[history["ts"] == ts].copy()
        if rows.empty:
            return collection_failure(cfg, ["指定时点没有快照"], now, a.dry_run)
        first = rows.iloc[0]
        futures = pd.DataFrame([{"sym": sym, "price": first[f"fut_{sym}"],
                                 "pct": first.get(f"fut_{sym}_pct")}
                                for sym in ("NQ", "ES", "VX", "CL", "GC")
                                if pd.notna(first.get(f"fut_{sym}"))])
        snap = {"asof": str(ts), "etf": rows, "futures": futures,
                "lead": {"nq_lead": first.get("nq_lead"), "nq_lead_daily": first.get("nq_lead_daily"),
                         "by_sym": {r["sym"]:r for r in futures.to_dict("records")}},
                "notes": ["离线回放；旧快照缺少新鲜度证据时不据以决策"]}
    else:
        try:
            snap = rt_snapshot(cfg, save=not (a.dry_run or a.no_save))
        except Exception as e:
            return collection_failure(cfg, [f"实时行情采集失败：{e}"], now, a.dry_run)
    if snap.get("etf") is None or snap["etf"].empty:
        return collection_failure(cfg, ["采集失败：实时行情全部缺失，无法定价"] + list(snap.get("notes") or []), now, a.dry_run)

    # 2. 出指令
    from strategy.nasdaq_intraday import plan
    from strategy.nasdaq_strategy import buy_scope
    scope = buy_scope(cfg)          # nasdaq.buy_only: 缩「能买谁」, 不缩「采集谁」
    p = plan(cfg, snap=snap, allowed_codes=scope)
    from live.nasdaq_intraday_brief import process_run
    process_run(cfg, p, now=now, dry_run=a.dry_run)
    return 0


def collection_failure(cfg, notes, now, dry_run):
    """采集失败时打印告警，不伪造决策计划。"""
    from live.nasdaq_intraday_brief import process_run
    p = {"mode": "collection_failed", "asof": str(now), "notes": notes,
         "buys": {"orders": [], "note": "采集失败，今日动作暂停"}, "sells": {"positions": []}}
    for note in notes:
        log.warning(note)
    process_run(cfg, p, now=now, dry_run=dry_run)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
