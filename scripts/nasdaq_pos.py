"""纳指 ETF 持仓录入(成交后手动/脚本调用)。

系统只给建议, 不知道你实际成交了什么 —— 这个脚本就是"把成交告诉系统"的入口。
没有它, 卖出建议无从计算(不知道成本谈不上止盈, 不知道持仓可能给出超卖数量)。

用法:
  python scripts/nasdaq_pos.py show
  python scripts/nasdaq_pos.py buy  513100 2000 2.3120
  python scripts/nasdaq_pos.py sell 513100 600  2.5600
  python scripts/nasdaq_pos.py buy  513100 2000 --price 2.3120 --date 2026-10-09
  python scripts/nasdaq_pos.py refresh            # 只滚动峰值(用日线+现价)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import load_config
from live import nasdaq_positions as pos


def parse_args():
    p = argparse.ArgumentParser(description="纳指 ETF 手动核验：未回填成交会导致预算重复使用、持仓与可卖数量失真；过期将告警数量待核实。")
    p.add_argument("cmd", choices=["show", "status", "buy", "sell", "fill", "refresh", "reconcile", "no-change", "submit", "intent", "order-fill", "cancel", "resolve-intent"],
                   help="show/status 查看；buy/sell/fill 回填；reconcile/no-change 核验；submit/intent/order-fill/cancel/resolve-intent 委托闭环；refresh 峰值")
    p.add_argument("code", nargs="?", help="6 位 ETF 代码, 如 513100")
    p.add_argument("shares", nargs="?", type=int, help="股数")
    p.add_argument("price", nargs="?", type=float, help="成交价；submit/intent 填委托最高占用单价（用于未决买入预算）")
    p.add_argument("--date", default=None, help="成交日期 YYYY-MM-DD(默认今天)")
    p.add_argument("--note", default="", help="备注")
    p.add_argument("--side", choices=["buy", "sell"], help="fill/submit/intent 成交或委托方向")
    p.add_argument("--trade-id", help="券商成交编号；批量可用批次号:行号，重放不重复记账")
    p.add_argument("--filled-at", help="实际成交时间（可带时区）")
    p.add_argument("--fee", type=float, default=0.0, help="成交费用，元")
    p.add_argument("--expected-version", help="可选 SHA-256 账本版本")
    p.add_argument("--snapshot", help='完整策略持仓 JSON 文件：{"positions":{"159941":{"shares":48000,"sellable_shares":null}},"cash_cny":null}')
    p.add_argument("--coverage-through", help="核验覆盖截至时间；行情刷新不续期核验")
    p.add_argument("--evidence", help="人工确认依据/券商快照来源说明")
    p.add_argument("--id", help="委托/建议编号")
    p.add_argument("--intent-id", help="已提交委托对应的建议编号")
    p.add_argument("--plan-version", help="建议计划版本")
    p.add_argument("--confirmed", action="store_true", help="已确认撤单成功；未确认不释放占用")
    return p.parse_args()


def main() -> int:
    a = parse_args()
    cfg = load_config()

    try:
        if a.cmd == "status":
            print(json.dumps(pos.ledger_status(cfg), ensure_ascii=False, indent=2))
            return 0
        if a.cmd == "show":
            print(pos.show(cfg))
            return 0
        if a.cmd == "refresh":
            pos.refresh_peak(cfg)
        elif a.cmd in ("reconcile", "no-change"):
            if not a.coverage_through or not a.evidence:
                raise ValueError("核验需要 --coverage-through 与 --evidence")
            if a.cmd == "reconcile":
                if not a.snapshot:
                    raise ValueError("reconcile 需要 --snapshot 完整策略快照 JSON 文件")
                result = pos.reconcile_snapshot(cfg, json.loads(Path(a.snapshot).read_text()),
                                                a.coverage_through, a.evidence)
            else:
                result = pos.confirm_no_change(cfg, a.coverage_through, a.evidence)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif a.cmd == "resolve-intent":
            pos.resolve_intent(cfg, a.id, a.evidence)
        elif a.cmd == "cancel":
            pos.cancel_order(cfg, a.id, confirmed=a.confirmed, evidence=a.evidence)
        else:
            if a.shares is None or a.price is None or (a.cmd != "order-fill" and not a.code):
                raise ValueError("用法: nasdaq_pos.py <动作> <代码> <股数> <价格>")
            if a.cmd in ("submit", "intent"):
                if not a.id or not a.side or not a.plan_version:
                    raise ValueError("委托/建议需要 --id --side --plan-version")
                args = dict(code=a.code, side=a.side, shares=a.shares, price=a.price, plan_version=a.plan_version)
                if a.cmd == "submit":
                    pos.submit_order(cfg, order_id=a.id, intent_id=a.intent_id, **args)
                else:
                    pos.record_intent(cfg, intent_id=a.id, **args)
            elif a.cmd == "order-fill":
                if not a.id or not a.trade_id:
                    raise ValueError("委托回执需要 --id --trade-id；代码位置可填对应标的")
                pos.record_order_fill(cfg, a.id, shares=a.shares, price=a.price,
                                      trade_id=a.trade_id, fee=a.fee, filled_at=a.filled_at or a.date)
            else:
                side = a.cmd if a.cmd in ("buy", "sell") else a.side
                result = pos.record_fill(cfg, code=a.code, side=side, shares=a.shares, price=a.price,
                                         fee=a.fee, trade_id=a.trade_id, filled_at=a.filled_at or a.date,
                                         expected_version=a.expected_version, _note=a.note)
                print("已存在，未重复记账" if result["already_exists"] else "成交已记入")
        print(pos.show(cfg))
        return 0
    except (ValueError, OSError) as e:
        print(f"录入被拒绝: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
