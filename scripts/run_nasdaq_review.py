"""输出纳指盘后复盘和迭代纪要。默认在本地保存，--dry-run 仅预览。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import ensure_dir, load_config, resolve_data_path, setup_logger

log = setup_logger("scripts.run_nasdaq_review")


def parse_args():
    p = argparse.ArgumentParser(description="生成纳指盘后复盘及迭代纪要")
    p.add_argument("--dry-run", action="store_true", help="预览，不保存复盘和迭代结果，不自动应用改动")
    p.add_argument("--sweep", action="store_true", help="跑参数扫描(耗时)")
    p.add_argument("--mine", action="store_true", help="扫候选因子")
    return p.parse_args()


def main() -> int:
    from strategy.nasdaq_review import run
    args = parse_args()
    cfg = load_config()
    if args.dry_run:
        # save=False 只控制落盘，预览还须关闭自动应用参数。
        ns = cfg.get("nasdaq") or {}
        iteration = {**(ns.get("iterate") or {}), "auto_promote": False}
        cfg = {**cfg, "_preview": True, "nasdaq": {**ns, "iterate": iteration}}
    out = run(cfg, save=not args.dry_run)
    print(out["markdown"])

    try:
        from strategy.nasdaq_agent import iterate, render_iteration_md
        result = iterate(cfg, review=out["review"], run_sweep=args.sweep,
                         run_mine=args.mine, save=not args.dry_run)
        text = render_iteration_md(result)
    except Exception as exc:
        print(f"⚠️ 策略迭代失败：{exc}")
        return 1
    print("\n" + text)
    if not args.dry_run:
        base = resolve_data_path(cfg.get("paths", {}).get("nasdaq_dir", "data/nasdaq"))
        path = ensure_dir(base / "review") / f"{out['review']['date']}_iter.md"
        path.write_text(text, encoding="utf-8")
        log.info("迭代纪要已落盘: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
