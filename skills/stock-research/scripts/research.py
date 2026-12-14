"""Stock Agent 跨目录入口。使用仓库自己的 Python 环境，stdout 输出一个 JSON 对象。"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]

_BRIEFS = {
    "nasdaq-daily": "run_nasdaq_daily.py",
    "nasdaq-intraday": "run_nasdaq_intraday.py",
    "nasdaq-review": "run_nasdaq_review.py",
    "etf-intraday": "run_intraday_etf.py",
}


def preview_brief(kind, live=False):
    """只给调用方返回文本。默认读缓存，实时采集须显式指定。"""
    if live and not kind.endswith("-intraday"):
        raise ValueError("--live 仅适用于盘中简报")
    if kind == "etf-intraday" and not live:
        cached = ROOT / "data/cache/intraday_brief_latest.md"
        if not cached.is_file():
            raise ValueError("尚无本地 ETF 盘中简报。交易时段可使用 brief etf-intraday --live")
        return {"kind": kind, "mode": "cached", "text": cached.read_text(encoding="utf-8").strip()}

    cmd = [sys.executable, str(ROOT / "scripts" / _BRIEFS[kind]), "--dry-run"]
    if kind == "nasdaq-intraday" and not live:
        cmd.append("--skip-collect")
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=300)
    text = proc.stdout.strip()
    result = {"kind": kind, "mode": "live" if live else "cached", "text": text}
    if live and not text and (proc.returncode == 0 or (kind == "etf-intraday" and proc.returncode == 1)):
        result.update(skipped=True, reason="盘中任务未启用或当前不在交易时段")
    elif proc.returncode or not text:
        result["error"] = "未能生成有效简报，请核对行情、快照和本地配置。"
    return result


def invoke(args):
    if args.action == "brief":
        return preview_brief(args.kind, args.live)

    from agent import daily_research, portfolio, research_memory as memory
    from common import load_config
    from live.research_digest import export_digest

    model, cfg = portfolio.settings(), load_config()
    root = memory.research_root(cfg)
    if args.action == "daily":
        result = daily_research.daily(cfg, model, lookback=args.lookback)
        return dict(result, digest=export_digest(root))
    if args.action == "prices":
        return daily_research.prices(model, args.code, args.period, args.as_of)
    if args.action == "search":
        return memory.lookup(root, code=args.code, query=args.query, kind=args.kind, limit=args.limit)
    if args.action == "status":
        return memory.progress(root)
    if args.action == "read":
        from collector.research_read import read_source
        return read_source(root, args.id)
    if args.action == "learn":
        data = json.loads(sys.stdin.read(32769))
        if not isinstance(data, dict):
            raise ValueError("请用标准输入提供单条 JSON 笔记")
        result = memory.remember(root, data, daily_research.shanghai_now().isoformat(),
                                 daily_research.universe(model), model["benchmark"])
        return dict(result, digest=export_digest(root))
    if args.action == "audit":
        report, out = portfolio.run(model, args.as_of, audit=True, save=args.save)
        return {**{k: report.get(k) for k in ("as_of", "verdict", "metrics", "experiment", "warnings", "problems")},
                "archive": str(out) if out else None}
    from agent.tools import t_portfolio_review
    return t_portfolio_review(cfg, code=args.code)


def main():
    parser = argparse.ArgumentParser(description="A 股价值与 ETF 组合研究助手，输出 JSON")
    commands = parser.add_subparsers(dest="action", required=True)
    brief = commands.add_parser("brief", help="向调用 Agent 返回简报文本，不发送消息或登记委托")
    brief.add_argument("kind", choices=list(_BRIEFS))
    brief.add_argument("--live", action="store_true", help="盘中简报显式联网，默认只用缓存")
    daily = commands.add_parser("daily", help="联网检索、更新行情、复盘并追加本地研究库")
    daily.add_argument("--lookback", type=int, choices=range(1, 32), default=14, metavar="1..31")
    commands.add_parser("status", help="最近任务、知识库统计和待复核假设")
    prices = commands.add_parser("prices", help="只读缓存中的股价和 RSI")
    prices.add_argument("--code", default="")
    prices.add_argument("--as-of", metavar="YYYY-MM-DD")
    prices.add_argument("--period", type=int, default=14)
    search = commands.add_parser("search", help="检索原始来源、研究笔记及历史核验")
    search.add_argument("--code", default="")
    search.add_argument("--query", default="")
    search.add_argument("--kind", choices=["report","news","filing","fact","view","hypothesis"], default="")
    search.add_argument("--limit", type=int, default=10)
    commands.add_parser("read", help="联网读取已索引的公开研报首页或新闻节选，不保存正文").add_argument("id")
    commands.add_parser("learn", help="从 stdin 保存有来源的 JSON 笔记")
    portfolio = commands.add_parser("portfolio", help="读取最新组合、样本外和前瞻结果")
    portfolio.add_argument("--code", default="")
    audit = commands.add_parser("audit", help="离线复算组合及压力测试")
    audit.add_argument("--as-of", metavar="YYYY-MM-DD")
    audit.add_argument("--save", action="store_true", help="保存审计，当期复盘会写入模拟账")
    args = parser.parse_args()
    try:
        result = invoke(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 2 if result.get("errors") or result.get("problems") or result.get("error") else 0
    except (ValueError, KeyError, TypeError, OSError, ImportError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}，{exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not (ROOT / "agent" / "daily_research.py").is_file():
        sys.exit("请从 stock_agent 仓库的 skills/stock-research 调用，安装时保留目录符号链接。")
    if python.is_file() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
