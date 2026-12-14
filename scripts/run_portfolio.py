"""组合研究入口。只写研究缓存，不读写真实持仓、不推送。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.portfolio import run, settings
from live.portfolio_brief import brief


def after_close(now):
    """交易日调度用。日历查询失败时中止，避免把节假日当作新信号日。"""
    if now.weekday() >= 5:
        return False
    if now.hour < 16:
        raise ValueError("请等待北京时间 16 点后的完整日线")
    from collector.aux_collector import get_trade_dates
    today = str(now.date())
    try:
        calendar = get_trade_dates(start=f"{now.year}-01-01")
    except Exception as exc:
        raise ValueError(f"交易日历查询失败，{exc}") from exc
    if not calendar or calendar[-1] < today:
        raise ValueError("交易日历尚未覆盖今天")
    return today in calendar


def main():
    parser = argparse.ArgumentParser(description="长期价值与右侧波段的年度滚动复盘")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="联网更新价格和年报，再运行复盘")
    mode.add_argument("--after-close", action="store_true", help="仅在交易日收盘后联网更新，非交易日跳过")
    mode.add_argument("--as-of", metavar="YYYY-MM-DD", help="历史截面回放，不更新最新报告")
    parser.add_argument("--no-save", action="store_true", help="只读本地缓存，不写结果")
    parser.add_argument("--audit", action="store_true", help="加做起投月、股票池、延迟执行及合并现金流检验")
    parser.add_argument("--config", type=Path, help="另用一份组合 YAML")
    args = parser.parse_args()
    try:
        if args.after_close:
            import pandas as pd
            if not after_close(pd.Timestamp.now(tz="Asia/Shanghai")):
                print("非交易日，跳过组合研究更新。")
                return 0
        report, out = run(settings(args.config), args.as_of, update=args.refresh or args.after_close,
                          save=not args.no_save, require_today=args.after_close, audit=args.audit)
    except (OSError, ValueError, KeyError) as e:
        parser.exit(1, f"组合研究未完成，{e}\n")
    print(brief(report))
    if out:
        print(f"研究档案保存在 {out}")
    return 2 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
