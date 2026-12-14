"""打印盘中 ETF 简报。默认仅在交易时段运行，并在本地保存最新简报。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import setup_logger

log = setup_logger("scripts.run_intraday_etf")


def parse_args():
    p = argparse.ArgumentParser(description="盘中 ETF 策略简报")
    p.add_argument("--force", action="store_true", help="跳过交易日/时段校验(测试用)")
    p.add_argument("--dry-run", action="store_true", help="查询实时快照并用缓存趋势预览，不写缓存和简报")
    return p.parse_args()


def main():
    args = parse_args()
    from live.intraday_brief import run
    code = run(force=args.force, dry_run=args.dry_run)
    if code == 1:
        log.info("本轮跳过(非交易时间)")
    elif code == 2:
        log.error("本轮执行失败, 详见日志")
    sys.exit(code)


if __name__ == "__main__":
    main()
