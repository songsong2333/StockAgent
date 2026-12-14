"""每日加仓/减仓建议: 收盘后刷新组合研究 -> 算目标权重变化 -> 推送到微信(Server酱)。

用法:
  python scripts/run_research_advice.py              # 交易日收盘后完整运行并推送
  python scripts/run_research_advice.py --dry-run     # 只打印, 不推送
  python scripts/run_research_advice.py --force       # 忽略当日去重, 强制重推
  python scripts/run_research_advice.py --skip-refresh # 跳过联网刷新, 只用现有缓存

退出码: 0 正常或休市跳过, 1 运行失败, 2 推送失败或研究证据不足。
口径: 建议只相对模型目标权重, 不代表真实持仓; 本脚本不下单。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from common import load_config, resolve_data_path, setup_logger
from live import research_advice as advice
from live.wechat_push import notify_wechat

log = setup_logger("scripts.run_research_advice")

STATE = ROOT / "data/cache/logs/research_advice_state.json"


def parse_args():
    p = argparse.ArgumentParser(description="每日加仓/减仓建议推送")
    p.add_argument("--dry-run", action="store_true", help="只打印, 不推送")
    p.add_argument("--force", action="store_true", help="忽略当日已推送记录")
    p.add_argument("--skip-refresh", action="store_true", help="跳过联网刷新")
    return p.parse_args()


def refresh(skip: bool):
    """收盘后联网刷新组合研究。返回 (report, run_dir); 休市返回 (None, None)。"""
    from agent.portfolio import latest_report, run, settings
    from scripts.run_portfolio import after_close

    model = settings()
    if skip:
        report = latest_report()
        if report is None:
            raise ValueError("尚无已发布的组合研究报告")
        out = advice.run_dir_for(resolve_data_path(model["directory"]), report)
    else:
        if not after_close(pd.Timestamp.now(tz="Asia/Shanghai")):
            log.info("非交易日, 跳过组合研究更新")
            return None, None
        report, out = run(model, None, update=True, save=True, require_today=True)
    if report.get("problems"):
        log.warning("组合研究存在问题: " + "；".join(report["problems"]))
    return report, Path(out) if out else None


def rsi_rows(model, report):
    """组合池的收盘 RSI。缺价或预热不足由上游标 warnings, 这里不补数。"""
    from agent.daily_research import prices

    try:
        return prices(model, "", 14, report.get("as_of")).get("rows") or []
    except (ValueError, KeyError, OSError) as e:
        log.warning(f"RSI 读取失败, 本次不展示: {e}")
        return []


def main():
    args = parse_args()
    cfg = load_config()
    try:
        report, run_dir = refresh(args.skip_refresh)
    except (ValueError, OSError, KeyError) as e:
        # 不吞掉原因: 行情未就绪 / 日历未覆盖 / 数据源失败 都要能一眼看出来
        log.error(f"组合研究刷新失败, 本次不推送: {type(e).__name__}, {e}")
        print(f"研究刷新失败，未推送：{e}")
        return 1
    if report is None:
        print("非交易日, 跳过。")
        return 0

    forward = report.get("forward") or {}
    if report.get("problems") or forward.get("conflict") or forward.get("pending_reason"):
        log.warning("组合研究暂停展示目标权重，本次不推送")
        return 2
    table = advice.target_table(run_dir) if run_dir else pd.DataFrame()
    if table.empty or str(table.index[-1].date()) != report.get("as_of"):
        log.error(f"缺少与报告行情日一致的目标权重表: {run_dir}")
        return 1
    delta = advice.target_delta(table, report.get("as_of"))
    swing = [advice.swing_gap(r, float(report["config"]["swing"]["er_min"]))
             for r in report.get("swing") or []]
    from agent.portfolio import settings
    model = settings()
    body = advice.render(report, delta, swing, rsi_rows(model, report),
                         float(report["config"].get("capital") or 1000000),
                         float(report["config"]["swing"]["er_min"]))
    title = advice.render_title(delta)
    print(f"# {title}\n\n{body}")

    day = delta.get("as_of")
    state = {}
    if STATE.is_file():
        try:
            state = json.loads(STATE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("推送状态文件损坏, 视为未推送")
    if not args.force and state.get("last_as_of") == day and state.get("pushed"):
        log.info(f"{day} 已推送过, 跳过(用 --force 重推)")
        return 0
    if args.dry_run:
        log.info("dry-run: 不推送")
        return 0

    if not notify_wechat(cfg, title, body):
        return 2
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"last_as_of": day, "pushed": True,
                                 "at": pd.Timestamp.now().isoformat(timespec="seconds"),
                                 "title": title}, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
