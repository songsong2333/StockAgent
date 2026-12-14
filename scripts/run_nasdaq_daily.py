"""输出纳指每日简报。默认更新行情并本地归档，--dry-run 只用已有缓存预览。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import load_config, setup_logger
from live.nasdaq_brief import build_brief, save_brief

log = setup_logger("scripts.run_nasdaq_daily")


def parse_args():
    p = argparse.ArgumentParser(description="生成纳指每日简报")
    p.add_argument("--dry-run", action="store_true", help="只读预览，跳过采集、归档和迭代")
    p.add_argument("--skip-collect", action="store_true", help="使用本地行情")
    p.add_argument("--no-agent", action="store_true", help="不运行策略迭代")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    notes = []
    if args.dry_run:
        cfg = {**cfg, "_preview": True}
    elif not args.skip_collect:
        try:
            from collector.nasdaq_collector import update_all
            result = update_all(cfg)
            notes = [f"{k}: {v}" for k, v in (result.get("failed") or {}).items()]
            if not result.get("ok", True) and not notes:
                notes.append("采集器未确认成功")
        except Exception as exc:
            notes.append(str(exc)[:200])

    from strategy.nasdaq_strategy import run, buy_scope
    res = run(cfg, allowed_codes=buy_scope(cfg))
    brief = build_brief(cfg, res)
    if notes:
        warning = "⚠️ 数据告警：采集未完成，以下结论可能基于陈旧数据。" + "、".join(notes)
        brief["text"] = warning + "\n" + brief["text"]
    print(brief["text"])
    if args.dry_run:
        return 0

    from strategy.nasdaq_review import save_signal
    log.info("简报已落盘: %s", save_brief(cfg, brief))
    try:
        save_signal(cfg, res)
    except Exception as exc:
        log.warning("信号落盘失败: %s", exc)

    if not args.no_agent:
        try:
            from strategy.nasdaq_agent import iterate
            it = iterate(cfg, save=True)
            log.info("迭代诊断=%s，建议=%s，应用=%s", it["diagnosis"]["kind"],
                     len(it.get("proposals") or []), len(it.get("applied") or []))
        except Exception as exc:
            log.warning("策略迭代失败: %s", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
