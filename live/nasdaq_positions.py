"""纳指 ETF 持仓台账 —— 波段卖出建议的前提。

为什么需要它(而不是"策略自己假装有仓位")
--------------------------------------------------------------------
"目标卖出价 + 卖出数量"必须建立在【真实持仓】上:
  · 止盈价要相对【成本价】算(entry + k×ATR), 没有成本就无所谓止盈;
  · 移动止损要相对【建仓以来最高收盘价（盘中调用时含实时新高）】算(peak - m×ATR), 峰值必须逐日滚动;
  · 卖出数量不能超过持仓 —— 否则会给出"卖 2000 股"而账户里只有 1000 股;
  · 同一天不重复买: 日预算已经用掉了多少, 要能从成交记录里读出来。
所以本模块是"系统建议"与"你的账户"之间唯一的契约。

设计取舍
--------------------------------------------------------------------
· 存 JSON 而不是 parquet: 这是【状态】不是【历史数据】, 要能人工打开看一眼、
  出问题时能手改。成交日志(log)与持仓(positions)放同一个文件, 避免两份真相。
· 不自动下单、不自动记账: 只提供 `buy/sell` 命令由你(或脚本)在成交后录入。
  系统不会假装知道成交了什么 —— 它只知道你告诉它的。
· peak 自动滚动: 用日线(建仓日至今最高收盘) ∪ 台账旧值 ∪ 当前实时价, 三者取最大。
  这样即使你几天没录入, 移动止损也不会因为峰值停滞而失真。
"""
from __future__ import annotations

import json
import math
import os
import hashlib
import tempfile
import fcntl
import uuid
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from common import setup_logger

log = setup_logger("live.nasdaq_positions")


def _path(cfg: dict) -> Path:
    from collector.nasdaq_collector import nasdaq_dir
    return nasdaq_dir(cfg) / "positions.json"


class LedgerError(ValueError):
    """账本未知或损坏：调用方必须停止交易计划，不能按空仓处理。"""


class LedgerConflict(LedgerError):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")


def _empty() -> dict:
    return {"written_at": None, "last_trade_recorded_at": None,
            "last_trade_effective_at": None, "positions": {}, "realized_cny": 0.0, "log": [], "submitted_orders": [],
            "unresolved_intents": [], "reconciliation": {}, "peak_refreshed_at": None}


@contextmanager
def _locked(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_suffix(".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _version(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _validate(st):
    if not isinstance(st, dict) or not isinstance(st.get("positions"), dict):
        raise LedgerError("corrupt: 缺少 positions 对象")
    def number(v):
        return type(v) in (int, float) and math.isfinite(v)
    for code, pos in st["positions"].items():
        if (not isinstance(code, str) or len(code) != 6 or not code.isdigit()
                or not isinstance(pos, dict) or pos.get("code") != code):
            raise LedgerError("corrupt: 持仓代码不一致")
        if type(pos.get("shares")) is not int or pos["shares"] <= 0:
            raise LedgerError("corrupt: 股数必须是正整数")
        if not number(pos.get("avg_cost")) or not number(pos.get("peak")) or pos["peak"] < 0:
            raise LedgerError("corrupt: 成本/峰值必须为有限数值（成本允许为负）")
    if not number(st.get("realized_cny", 0.0)) or not isinstance(st.get("log", []), list):
        raise LedgerError("corrupt: 成交流水/已实现盈亏无效")
    trade_ids = set()
    for r in st.get("log", []):
        if (not isinstance(r, dict) or r.get("side") not in ("buy", "sell")
                or not isinstance(r.get("code"), str) or len(r["code"]) != 6
                or not r["code"].isdigit() or type(r.get("shares")) is not int
                or r["shares"] <= 0 or not number(r.get("price")) or r["price"] <= 0
                or not number(r.get("amount"))):
            raise LedgerError("corrupt: 成交流水结构无效")
        if not number(r.get("fee", 0.0)) or r.get("fee", 0.0) < 0:
            raise LedgerError("corrupt: 成交费用无效")
        if "trade_id" in r:
            identity = r["trade_id"]
            if not isinstance(identity, str) or not identity or identity in trade_ids:
                raise LedgerError("corrupt: 成交编号重复或无效")
            trade_ids.add(identity)
        for key in ("filled_at", "ts"):
            if r.get(key):
                try:
                    _timestamp(r[key])
                except ValueError as e:
                    raise LedgerError("corrupt: 成交时间无效") from e
    for key in ("submitted_orders", "unresolved_intents"):
        if not isinstance(st.get(key, []), list):
            raise LedgerError(f"corrupt: {key} 必须为列表")
        ids = set()
        for o in st.get(key, []):
            if (not isinstance(o, dict) or not isinstance(o.get("id"), str) or not o["id"]
                    or o["id"] in ids or o.get("side") not in ("buy", "sell")
                    or not isinstance(o.get("code"), str) or len(o["code"]) != 6 or not o["code"].isdigit()
                    or type(o.get("shares")) is not int or o["shares"] <= 0
                    or not number(o.get("price")) or o["price"] <= 0
                    or o.get("status") not in ("pending", "partial", "filled", "cancelled")
                    or type(o.get("filled_shares")) is not int or not 0 <= o["filled_shares"] <= o["shares"]
                    or not isinstance(o.get("plan_version"), str) or not o["plan_version"]
                    or not isinstance(o.get("submitted_at"), str)):
                raise LedgerError(f"corrupt: {key} 委托结构无效")
            if ((o["status"] == "pending" and o["filled_shares"] != 0)
                    or (o["status"] == "partial" and not 0 < o["filled_shares"] < o["shares"])
                    or (o["status"] == "filled" and o["filled_shares"] != o["shares"])):
                raise LedgerError("corrupt: 委托状态与成交量矛盾")
            ids.add(o["id"])
    rec = st.get("reconciliation", {})
    if not isinstance(rec, dict) or not isinstance(rec.get("differences", []), list):
        raise LedgerError("corrupt: 核验结构无效")
    baseline = rec.get("baseline")
    if baseline is not None and (not isinstance(baseline, dict)
            or not isinstance(baseline.get("positions"), dict)
            or type(baseline.get("log_index")) is not int
            or not 0 <= baseline["log_index"] <= len(st.get("log", []))):
        raise LedgerError("corrupt: 核验基线无效")
    if baseline is not None:
        for c, n in baseline["positions"].items():
            if not isinstance(c, str) or len(c) != 6 or not c.isdigit() or type(n) is not int or n < 0:
                raise LedgerError("corrupt: 核验基线股数无效")
    for key in ("checked_at", "verified_at", "coverage_through", "verified_coverage_through"):
        if rec.get(key):
            try:
                _timestamp(rec[key])
            except ValueError as e:
                raise LedgerError("corrupt: 核验时间无效") from e
    if rec.get("snapshot") is not None:
        try:
            _snapshot({"positions": rec["snapshot"], "cash_cny": rec.get("cash_cny")})
        except (ValueError, TypeError, AttributeError) as e:
            raise LedgerError("corrupt: 核验快照无效") from e
    # 包括未知扩展字段在内，拒绝 JSON 中的 NaN/Infinity。
    try:
        json.dumps({k: v for k, v in st.items() if not k.startswith("_")}, allow_nan=False)
    except (ValueError, TypeError) as e:
        raise LedgerError(f"corrupt: 非有限数值或无效结构: {e}") from e


def _atomic(p, payload):
    fd, name = tempfile.mkstemp(prefix=p.name + ".", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, p)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _write(p, st):
    _validate(st)
    st["written_at"] = _now()
    payload = json.dumps({k: v for k, v in st.items() if not k.startswith("_")},
                         ensure_ascii=False, indent=1, allow_nan=False)
    if p.exists():
        _atomic(p.with_suffix(".json.bak"), p.read_text(encoding="utf-8"))
    _atomic(p, payload)
    if not p.with_suffix(".json.bak").exists():
        _atomic(p.with_suffix(".json.bak"), payload)
    _atomic(p.with_suffix(".initialized"), "initialized\n")
    st["_version"] = _version(p)
    st["_ledger_path"] = str(p)
    st["_status"] = "valid_nonempty" if st["positions"] else "valid_empty"


def load(cfg: dict) -> dict:
    """预览只读取原子替换的账本快照，不创建锁文件，也不回写旧格式或诊断文件。"""
    p = _path(cfg)
    preview = cfg.get("_preview", False)
    with nullcontext() if preview else _locked(p):
        if not p.exists():
            if p.with_suffix(".initialized").exists() or p.with_suffix(".json.bak").exists():
                raise LedgerError("missing_uninitialized: 已初始化账本丢失，持仓未知，禁止写回")
            st = _empty()
            st.update(_status="missing_uninitialized", _version=None, _ledger_path=str(p))
            if preview:
                st["_preview"] = True
            return st
        # 即使首次见到的文件已损坏，也记录它曾存在；删除坏账不能变成首次空仓。
        if not preview:
            _atomic(p.with_suffix(".initialized"), "initialized\n")
        try:
            raw = p.read_bytes()
            st = json.loads(raw.decode("utf-8"))
            _validate(st)
        except Exception as e:
            # 保留原文件及已有备份；另存坏账快照与诊断，不自动恢复。
            if not preview:
                p.with_suffix(".json.corrupt").write_bytes(p.read_bytes())
                p.with_suffix(".json.diagnostic").write_text(f"corrupt: {e}", encoding="utf-8")
            raise LedgerError(f"corrupt: {p}: {e}; 数量未知，禁止写回") from e
        st.setdefault("submitted_orders", [])
        st.setdefault("unresolved_intents", [])
        st.setdefault("reconciliation", {})
        st.setdefault("log", [])
        st.setdefault("realized_cny", 0.0)
        st.update(_version=hashlib.sha256(raw).hexdigest(), _ledger_path=str(p),
                  _status="valid_nonempty" if st["positions"] else "valid_empty")
        if preview:
            st["_preview"] = True
        if "last_trade_recorded_at" not in st:
            st["last_trade_recorded_at"] = st.get("updated")
            st["last_trade_effective_at"] = None  # 旧 updated 不能证明实际成交时间
            st.pop("updated", None)
            if not preview:
                _write(p, st)
        return st


def save(cfg: dict, st: dict) -> Path:
    if cfg.get("_preview") or st.get("_preview"):
        raise LedgerError("预览账本只读，禁止写回")
    p = _path(cfg)
    with _locked(p):
        if st.get("_ledger_path") != str(p) or "_version" not in st:
            raise LedgerError("账本未通过 load 校验，禁止写回")
        if _version(p) != st["_version"]:
            raise LedgerConflict("账本版本已变化，重新加载后再操作")
        if not p.exists() and p.with_suffix(".initialized").exists():
            raise LedgerError("已初始化账本丢失，禁止写回")
        _write(p, st)
    return p


def _known(st):
    _validate(st)
    if st.get("_status") == "missing_uninitialized":
        raise LedgerError("missing_uninitialized: 尚未初始化，数量未知；请先录入成交或显式初始化")



def get(cfg: dict, code: str, st: Optional[dict] = None) -> Optional[dict]:
    st = st if st is not None else load(cfg)
    _known(st)
    return st["positions"].get(str(code).zfill(6))


def _norm(code: str) -> str:
    return str(code).strip().zfill(6)


# ------------------------------------------------------------------ 记账
def _timestamp(value):
    try:
        t = pd.Timestamp(value)
        if pd.isna(t):
            raise ValueError("empty timestamp")
        # Account times without a timezone use the account's Asia/Shanghai clock.
        return t.tz_localize("Asia/Shanghai") if t.tzinfo is None else t.tz_convert("Asia/Shanghai")
    except Exception as e:
        raise ValueError(f"无效时间: {value}") from e


def _fill(st, *, code, side, shares, price, fee=0.0, trade_id=None, filled_at=None):
    code = _norm(code)
    if len(code) != 6 or not code.isdigit() or side not in ("buy", "sell"):
        raise ValueError("成交代码/方向无效")
    if type(shares) is not int or shares <= 0:
        raise ValueError("成交股数必须为正整数")
    if not math.isfinite(float(price)) or price <= 0 or not math.isfinite(float(fee)) or fee < 0:
        raise ValueError("成交价格必须为正、费用必须非负且有限")
    effective = str(filled_at) if filled_at is not None else _now()
    _timestamp(effective)
    # 每次独立手工录入为一个批次；批量导入可显式提供 batch_id:line_number。
    identity = str(trade_id) if trade_id is not None else f"{uuid.uuid4().hex}:1"
    if not identity.strip():
        raise ValueError("trade_id 不得为空")
    old = next((r for r in st["log"] if r.get("trade_id") == identity), None)
    if old:
        if any(old.get(k, 0.0) != v for k, v in
               (("code", code), ("side", side), ("shares", shares), ("price", price), ("fee", fee))):
            raise LedgerConflict("trade_id 已存在但成交内容不同")
        if filled_at is not None and _timestamp(old["filled_at"]) != _timestamp(filled_at):
            raise LedgerConflict("trade_id 已存在但成交时间不同")
        return {"already_exists": True, "trade_id": identity, "fill": old,
                "position": st["positions"].get(code)}
    pos = st["positions"].get(code)
    if side == "sell" and (not pos or shares > pos["shares"]):
        raise ValueError(f"{code} 无持仓或卖出超过持仓")
    # 首次使用新流水时留存迁移基线；它本身不构成用户核验。
    st.setdefault("reconciliation", {}).setdefault("baseline", {
        "positions": {c: h["shares"] for c, h in st["positions"].items()},
        "log_index": len(st["log"]), "coverage_through": None})
    if pos is None:
        pos = {"code": code, "name": "", "shares": 0, "avg_cost": 0.0,
               "opened": str(effective)[:10], "peak": price, "note": ""}
    pnl = None
    if side == "buy":
        total = pos["shares"] + shares
        pos["avg_cost"] = round((pos["shares"] * pos["avg_cost"] + shares * price + fee) / total, 4)
        pos["shares"] = total
        pos["peak"] = max(pos["peak"], price)
        st["positions"][code] = pos
    else:
        pnl = round(shares * (price - pos["avg_cost"]) - fee, 2)
        st["realized_cny"] = round(st["realized_cny"] + pnl, 2)
        pos["shares"] -= shares
        if not pos["shares"]:
            st["positions"].pop(code)
    row = {"trade_id": identity, "ts": _now(), "filled_at": effective,
           "date": str(_timestamp(effective).date()), "code": code, "side": side,
           "shares": shares, "price": price, "fee": fee, "amount": round(shares * price, 2)}
    if pnl is not None:
        row["realized"] = pnl
    st["log"].append(row)
    st["last_trade_recorded_at"] = row["ts"]
    st["last_trade_effective_at"] = effective
    return {"already_exists": False, "trade_id": identity, "fill": row, "position": pos}


def record_fill(cfg, *, code, side, shares, price, fee=0.0, trade_id=None,
                filled_at=None, expected_version=None, _save_it=True, _note="", _order_id=None):
    """唯一真实成交入口。内部兼容参数支持旧 dry-run 和委托关联原子记账。"""
    st = load(cfg)
    order = None
    if _order_id is not None:
        order = next((o for o in st.get("submitted_orders", []) if o["id"] == _order_id), None)
        if order is None or order["code"] != _norm(code) or order["side"] != side:
            raise ValueError("未知委托或成交方向不匹配")
        replay = next((r for r in st["log"] if r.get("trade_id") == trade_id), None)
        if replay and replay.get("order_id") != _order_id:
            raise LedgerConflict("回执已属于其他委托或独立成交")
        if not replay and (order["status"] not in ("pending", "partial") or
                           shares > order["shares"] - order["filled_shares"]):
            raise ValueError("成交超过未决委托余量")
    result = _fill(st, code=code, side=side, shares=shares, price=price, fee=fee,
                   trade_id=trade_id, filled_at=filled_at)
    if result["already_exists"]:
        return result
    if expected_version is not None and expected_version != st["_version"]:
        raise LedgerConflict("账本版本已变化")
    if order is not None:
        result["fill"]["order_id"] = _order_id
        order["filled_shares"] += shares
        order["status"] = "filled" if order["filled_shares"] == order["shares"] else "partial"
        order["updated_at"] = _now()
    if _note:
        result["position"]["note"] = _note
    if _save_it:
        try:
            save(cfg, st)
        except LedgerConflict:
            latest = load(cfg)
            if not any(r.get("trade_id") == result["trade_id"] for r in latest["log"]):
                raise
            return _fill(latest, code=code, side=side, shares=shares, price=price, fee=fee,
                         trade_id=result["trade_id"], filled_at=filled_at)
    return result


def _legacy_fill(cfg, code, side, shares, price, date, note, save_it):
    return record_fill(cfg, code=code, side=side, shares=int(shares), price=float(price),
                       filled_at=date, _note=note, _save_it=save_it)["position"]


def buy(cfg: dict, code: str, shares: int, price: float,
        date: Optional[str] = None, note: str = "", save_it: bool = True) -> dict:
    return _legacy_fill(cfg, code, "buy", shares, price, date, note, save_it)


def sell(cfg: dict, code: str, shares: int, price: float,
         date: Optional[str] = None, note: str = "", save_it: bool = True) -> dict:
    return _legacy_fill(cfg, code, "sell", shares, price, date, note, save_it)


def record_intent(cfg, *, intent_id, code, side, shares, price, plan_version):
    st = load(cfg)
    _known(st)
    items = st.setdefault("unresolved_intents", [])
    row = _order_row(intent_id, code, side, shares, price, plan_version)
    if any(o["id"] == row["id"] for o in items):
        raise ValueError("intent id 已存在")
    items.append(row)
    save(cfg, st)
    return row


def _order_row(identity, code, side, shares, price, plan_version):
    code = _norm(code)
    if (not str(identity).strip() or len(code) != 6 or not code.isdigit()
            or side not in ("buy", "sell") or type(shares) is not int or shares <= 0
            or not math.isfinite(float(price)) or price <= 0 or not str(plan_version).strip()):
        raise ValueError("委托字段无效")
    return {"id": str(identity), "code": code, "side": side, "shares": shares,
            "price": float(price), "plan_version": str(plan_version), "submitted_at": _now(),
            "status": "pending", "filled_shares": 0, "cancel_requested_at": None}


def submit_order(cfg, *, order_id, code, side, shares, price, plan_version, intent_id=None):
    st = load(cfg)
    _known(st)
    row = _order_row(order_id, code, side, shares, price, plan_version)
    items = st.setdefault("submitted_orders", [])
    if any(o["id"] == row["id"] for o in items):
        raise ValueError("order id 已存在")
    if side == "sell" and shares > max(0, st["positions"].get(row["code"], {}).get("shares", 0)
                                      - pending_exposure(st)["reserved_shares"].get(row["code"], 0)):
        raise ValueError("未决卖单占用后余仓不足")
    if intent_id is not None:
        intents = st.setdefault("unresolved_intents", [])
        match = next((o for o in intents if o["id"] == intent_id), None)
        if match is None or any(match[k] != row[k] for k in ("code", "side", "shares", "price", "plan_version")):
            raise ValueError("intent 与已提交委托不匹配")
        intents.remove(match)
        row["intent_id"] = intent_id
    items.append(row)
    save(cfg, st)
    return row


def record_order_fill(cfg, order_id, *, shares, price, trade_id, fee=0.0, filled_at=None):
    """部分回执与委托余量在同一次版本写入提交。"""
    if trade_id is None or not str(trade_id).strip():
        raise ValueError("委托回执需要稳定 trade_id（可用批次号:行号）")
    st = load(cfg)
    order = next((o for o in st.get("submitted_orders", []) if o["id"] == order_id), None)
    if order is None:
        raise ValueError("未知委托")
    return record_fill(cfg, code=order["code"], side=order["side"], shares=shares,
                       price=price, trade_id=trade_id, fee=fee, filled_at=filled_at, _order_id=order_id)


def cancel_order(cfg, order_id, *, confirmed=False, evidence=None):
    st = load(cfg)
    order = next((o for o in st.get("submitted_orders", []) if o["id"] == order_id), None)
    if order is None or order["status"] not in ("pending", "partial"):
        raise ValueError("委托不可撤销")
    if confirmed and not evidence:
        raise ValueError("确认撤单需要凭据说明")
    order["cancel_requested_at"] = _now()
    if confirmed:
        order.update(status="cancelled", cancelled_at=_now(), cancellation_evidence=evidence)
    save(cfg, st)
    return order


def pending_exposure(st):
    amount, reserved = 0.0, {}
    for o in st.get("submitted_orders", []):
        if o["status"] not in ("pending", "partial"):
            continue
        remaining = o["shares"] - o["filled_shares"]
        if o["side"] == "buy":
            amount += remaining * o["price"]
        else:
            reserved[o["code"]] = reserved.get(o["code"], 0) + remaining
    return {"submitted_pending_buy": round(amount, 2), "reserved_shares": reserved}


def _snapshot(snapshot):
    raw = snapshot.get("positions", snapshot)
    if not isinstance(raw, dict):
        raise ValueError("snapshot.positions 必须为代码映射；快照须覆盖全部策略持仓")
    out = {}
    for code, value in raw.items():
        code = _norm(code)
        value = {"shares": value} if type(value) is int else value
        if not isinstance(value, dict) or len(code) != 6 or not code.isdigit():
            raise ValueError("快照代码/数量无效")
        shares, sellable = value.get("shares"), value.get("sellable_shares")
        if type(shares) is not int or shares < 0 or (sellable is not None and
                (type(sellable) is not int or not 0 <= sellable <= shares)):
            raise ValueError("快照持有数/可卖数无效")
        out[code] = {"shares": shares, "sellable_shares": sellable}
    cash = snapshot.get("cash_cny") if "positions" in snapshot else None
    if cash is not None and (not math.isfinite(float(cash)) or cash < 0):
        raise ValueError("快照现金无效")
    return out, cash


def reconcile_snapshot(cfg, snapshot, coverage_through, evidence):
    if not evidence:
        raise ValueError("核验需要凭据说明")
    coverage = _timestamp(coverage_through)
    if coverage > _timestamp(_now()):
        raise ValueError("核验覆盖时点不得在未来")
    actual, cash = _snapshot(snapshot)
    st = load(cfg)
    _known(st)
    rec = st.setdefault("reconciliation", {})
    base = rec.get("baseline") or {"positions": {c: h["shares"] for c, h in st["positions"].items()},
                                   "log_index": len(st["log"]), "coverage_through": None}
    if base.get("coverage_through") and coverage < _timestamp(base["coverage_through"]):
        raise ValueError("核验覆盖时点不得早于最近基线")
    theory = dict(base["positions"])
    differences = []
    theoretical_cash = base.get("cash_cny")
    for row in st["log"][base["log_index"]:]:
        effective = _timestamp(row.get("filled_at", row["date"]))
        if effective <= coverage:
            theory[row["code"]] = theory.get(row["code"], 0) + (1 if row["side"] == "buy" else -1) * row["shares"]
            if theoretical_cash is not None:
                theoretical_cash += (-1 if row["side"] == "buy" else 1) * row["amount"] - row.get("fee", 0)
    for c in sorted(set(theory) | set(actual)):
        expected, observed = theory.get(c, 0), actual.get(c, {}).get("shares", 0)
        if expected != observed:
            differences.append({"code": c, "expected_shares": expected, "snapshot_shares": observed})
    if cash is not None and theoretical_cash is not None and abs(cash - theoretical_cash) > .01:
        differences.append({"reason": "cash_mismatch", "expected_cash_cny": round(theoretical_cash, 2), "snapshot_cash_cny": cash})
    # 旧流水已含在迁移基线中，不能以历史覆盖快照覆盖当前账本。
    if any(_timestamp(r.get("filled_at", r["date"])) > coverage for r in st["log"]):
        differences.append({"reason": "coverage_before_recorded_fills"})
    rec.setdefault("history", []).append({"checked_at": _now(), "coverage_through": str(coverage_through),
                                          "evidence": evidence, "differences": deepcopy(differences),
                                          "snapshot": deepcopy(actual), "cash_cny": cash})
    rec.update(checked_at=_now(), coverage_through=str(coverage_through), evidence=evidence,
               differences=differences, snapshot=actual, cash_cny=cash)
    if not differences:
        rec["baseline"] = {"positions": {c: h["shares"] for c, h in actual.items()},
                           "log_index": len(st["log"]), "coverage_through": str(coverage_through), "cash_cny": cash if cash is not None else theoretical_cash,
                           "evidence": evidence, "verified_at": _now()}
        rec["verified_at"] = _now()
        rec["verified_coverage_through"] = str(coverage_through)
    save(cfg, st)
    return rec


def confirm_no_change(cfg, coverage_through, evidence):
    st = load(cfg)
    _known(st)
    if st.get("reconciliation", {}).get("differences"):
        raise LedgerError("存在核验差异，须提供持仓快照重新核验")
    snapshot = {"positions": {c: {"shares": p["shares"], "sellable_shares": None}
                               for c, p in st["positions"].items()}}
    return reconcile_snapshot(cfg, snapshot, coverage_through, evidence)


def ledger_status(cfg, st=None, now=None):
    st = load(cfg) if st is None else st
    rec = st.get("reconciliation", {})
    # 成交录入不是核验凭据；录入也不得刷新真实核验的有效期。
    latest = _timestamp(rec["verified_at"]) if rec.get("verified_at") else None
    age = max(0.0, (_timestamp(now or _now()) - latest).total_seconds() / 3600) if latest is not None else None
    hours = float((cfg.get("account") or {}).get("verification_max_age_hours", 72))
    if rec.get("differences"):
        status = "discrepancy"
    elif st.get("_status") == "missing_uninitialized":
        status = "unavailable"
    elif latest is None:
        recorded = st.get("last_trade_recorded_at")
        if recorded:
            age = max(0.0, (_timestamp(now or _now()) - _timestamp(recorded)).total_seconds() / 3600)
            status = "stale" if age > hours else "recorded_unverified"
        else:
            status = "unavailable"
    elif age > hours:
        status = "stale"
    elif not rec.get("verified_coverage_through"):
        status = "recorded_unverified"
    else:
        status = "verified"
    return {"status": status, "freshness_hours": int(age) if age is not None else None, "max_age_hours": hours,
            "last_trade_recorded_at": st.get("last_trade_recorded_at") if st.get("log") else "从未（无成交流水）",
            "last_trade_effective_at": st.get("last_trade_effective_at"),
            "last_reconciled_at": rec.get("checked_at"),
            "last_verified_at": rec.get("verified_at"),
            "coverage_through": rec.get("verified_coverage_through"),
            "last_check_coverage_through": rec.get("coverage_through"),
            "written_at": st.get("written_at"), "peak_refreshed_at": st.get("peak_refreshed_at"),
            "differences": rec.get("differences", []),
            "unresolved_intents": len(st.get("unresolved_intents", []))}


def account_constraints(cfg, st, quotes):
    """全部策略持仓只用同一行情快照；任何价格缺失就不冒充完整市值。"""
    prices = {str(r["code"]): r.get("price") for r in quotes}
    value = 0.0
    for c, h in st.get("positions", {}).items():
        px = prices.get(c)
        if px is None or not math.isfinite(float(px)) or px <= 0:
            value = None
            break
        value += h["shares"] * px
    return {"strategy_market_value_cny": value,
            "submitted_pending_buy": pending_exposure(st)["submitted_pending_buy"]}


def investment_display(st, market_value_cny=None):
    """仅展示：流水净额是核验基线之后已录入流水的净额，不等于账户全历史投入。

    book_cost_cny = Σ avg_cost × shares，允许负成本，与流水净额相互独立。
    book_cost_cny 和 net_invested_cny 只用于展示，不得传入 buy_allowance、
    build_buys、dca_plan、account_constraints 任一入口；不写入非真实成交流水。
    空流水无法证明净投入为零，因此返回 None。
    """
    detail = {c: {"shares": h["shares"], "avg_cost": h["avg_cost"],
                  "book_cost_cny": round(h["avg_cost"] * h["shares"], 2)}
              for c, h in st.get("positions", {}).items()}
    fills = st.get("log") or []
    return {"net_invested_cny": round(sum(
        (1 if r["side"] == "buy" else -1) * r["amount"] for r in fills), 2) if fills else None,
        "market_value_cny": market_value_cny,
        "book_cost_cny": round(sum(h["avg_cost"] * h["shares"] for h in detail.values()), 2),
        "book_cost_detail": detail}


def investment_text(display):
    """日频、盘中、CLI 共用的展示口径。"""
    detail = display.get("book_cost_detail") or {}
    negative = [f"{c} {h['book_cost_cny']:,.2f} 元" for c, h in detail.items() if h['book_cost_cny'] < 0]
    lines = [f"持仓账面成本（Σ 均价×股数）: {display.get('book_cost_cny', 0):,.2f} 元" +
             ("（含负成本持仓 " + "；".join(negative) + "）" if negative else "")]
    lines += [f"　{c} {h['shares']:,} 股 × {h['avg_cost']:.4f} = {h['book_cost_cny']:,.2f} 元"
              for c, h in detail.items()] if detail else ["　无持仓"]
    net = display.get("net_invested_cny")
    lines.append("累计净投入（已录入流水，不含核验基线前的持仓）: " +
                 ("未知（无成交流水）" if net is None else f"{net:,.2f} 元"))
    return "\n".join(lines)


# ------------------------------------------------------------------ 峰值滚动
def refresh_peak(cfg: dict, st: Optional[dict] = None, live: Optional[dict] = None,
                 save_it: bool = True, asof: Optional[str] = None) -> dict:
    """peak：建仓以来最高收盘价（盘中调用时含实时新高）。

    取旧峰值、建仓日至 asof 的最高收盘及实时价的最大值，不重置旧峰值。
    opened 缺失、非法或 NaT 时无法确认建仓区间，明确跳过日线候选，
    仅保留旧峰值并纳入实时新高；不把建仓前日线当成持仓峰值。
    写盘只更新技术时间，不更新 reconciliation 的核验时间或覆盖时点。
    live: {code: 现价} —— 盘中用, 让移动止损随盘中新高同步上移。
    """
    from collector.nasdaq_collector import load_etf_daily
    st = st if st is not None else load(cfg)
    _known(st)
    if cfg.get("_preview") or st.get("_preview"):
        st = deepcopy(st)
        st["_preview"] = True
        save_it = False
    live = live or {}
    for code, pos in st.get("positions", {}).items():
        cands = [float(pos.get("peak", 0.0) or 0.0)]
        try:
            d = load_etf_daily(cfg, code)
            if d is not None and not d.empty:
                d = d.copy()
                d["date"] = pd.to_datetime(d["date"])
                try:
                    opened = pd.Timestamp(pos["opened"]) if pos.get("opened") else None
                    if opened is None or pd.isna(opened):
                        raise ValueError("建仓日期缺失")
                    opened = opened.normalize()
                except (ValueError, TypeError, OverflowError):
                    log.debug(f"{code} 建仓日期未知：跳过日线峰值，仅用旧峰值与实时价")
                    opened = None
                if opened is None:
                    seg = None
                else:
                    seg = d[d["date"] >= opened]
                if seg is not None and asof:
                    seg = seg[seg["date"] <= pd.Timestamp(asof).normalize()]
                if seg is not None and not seg.empty:
                    cands.append(float(seg["close"].max()))
        except Exception as e:
            log.debug(f"{code} 峰值日线读取失败: {e}")
        if code in live and live[code]:
            cands.append(float(live[code]))
        pos["peak"] = round(max(cands), 4)
    if save_it:
        st["peak_refreshed_at"] = _now()
        save(cfg, st)
    return st


def today_orders(cfg: dict, date: Optional[str] = None,
                 st: Optional[dict] = None) -> Dict[str, dict]:
    """今日已成交流水 {code: {buy_shares, buy_amount, sell_shares}} —— 防止同日重复买入。"""
    st = st if st is not None else load(cfg)
    _known(st)
    d = date or datetime.now().strftime("%Y-%m-%d")
    out: Dict[str, dict] = {}
    for r in st.get("log", []):
        if str(r.get("date")) != d:
            continue
        c = _norm(r.get("code", ""))
        o = out.setdefault(c, {"buy_shares": 0, "buy_amount": 0.0, "sell_shares": 0,
                              "sell_amount": 0.0})
        if r.get("side") == "buy":
            o["buy_shares"] += int(r.get("shares", 0))
            o["buy_amount"] += float(r.get("amount", 0.0))
        elif r.get("side") == "sell":
            o["sell_shares"] += int(r.get("shares", 0))
            o["sell_amount"] += float(r.get("amount", 0.0))
    for o in out.values():
        o["buy_amount"] = round(o["buy_amount"], 2)
        o["sell_amount"] = round(o["sell_amount"], 2)
    return out


def _sellable(st, code, cfg):
    rec = st.get("reconciliation", {})
    if ledger_status(cfg, st)["status"] != "verified" or not rec.get("verified_at"):
        return None
    if any(r["code"] == code for r in st["log"][rec.get("baseline", {}).get("log_index", 0):]):
        return None
    return rec.get("snapshot", {}).get(code, {}).get("sellable_shares")


def holdings(cfg: dict, st: Optional[dict] = None) -> List[dict]:
    """持仓列表(带成本/峰值/浮动盈亏需要的字段)。"""
    st = st if st is not None else load(cfg)
    _known(st)
    out = []
    for code, pos in sorted(st.get("positions", {}).items()):
        s = int(pos.get("shares", 0))
        if s <= 0:
            continue
        out.append({"code": code, "name": pos.get("name", ""), "shares": s,
                    "avg_cost": float(pos.get("avg_cost", 0.0)),
                    "opened": pos.get("opened"), "peak": float(pos.get("peak", 0.0) or 0.0),
                    "cost_amount": round(s * float(pos.get("avg_cost", 0.0)), 2),
                    "note": pos.get("note", ""),
                    "reserved_shares": pending_exposure(st)["reserved_shares"].get(code, 0),
                    "sellable_shares": _sellable(st, code, cfg)})
    return out


def show(cfg: dict) -> str:
    """人类可读的持仓快照。"""
    st = load(cfg)
    hs = holdings(cfg, st)
    lines = [f"持仓 ({len(hs)} 只) | 已实现盈亏 {float(st.get('realized_cny', 0.0)):+,.2f} 元"]
    lines.append(status_text(ledger_status(cfg, st)))
    lines.append(investment_text(investment_display(st)) + "\n策略市值（敞口）: 待行情核实")
    lines.append(f"最近录入成交: {ledger_status(cfg, st)['last_trade_recorded_at'] or '未知'} "
                 f"| 实际成交时间: {st.get('last_trade_effective_at') or '未知'} "
                 f"| 技术写盘: {st.get('written_at') or '未知'}（不代表持仓新鲜度）")
    if not hs:
        lines.append("  (空仓 —— 卖出建议将给出'若建仓'的参考止盈价)")
    for h in hs:
        lines.append(f"  {h['code']} {h['name']}  {h['shares']} 股  均价 {h['avg_cost']:.4f}"
                     f"  成本 {h['cost_amount']:,.2f} 元  峰值（建仓以来最高收盘价（盘中调用时含实时新高）） {h['peak']:.4f}"
                     f"  建仓 {h['opened']}")
    tl = [r for r in st.get("log", [])][-8:]
    if tl:
        lines.append("最近成交:")
        for r in reversed(tl):
            lines.append(f"  {r.get('date')} {r.get('side'):<4} {r.get('code')} "
                         f"{r.get('shares')} 股 @ {r.get('price')}")
    return "\n".join(lines)




def status_text(status, compact=False):
    state = status.get("status", "unavailable")
    if state == "verified" and not status.get("coverage_through"):
        state = "recorded_unverified"
    warning = " ⚠️ 数量待核实；请回填成交或主动核验" if state != "verified" else ""
    if compact:
        return f"账本状态: {state}{warning}"
    return (f"账本状态: {state}{warning}\n"
            f"最近录入成交: {status.get('last_trade_recorded_at') or '未知'} | "
            f"最近核验覆盖时点: {status.get('coverage_through') or '未知'} | "
            f"账本新鲜度(小时): {status.get('freshness_hours')} | "
            f"未确认建议: {status.get('unresolved_intents', 0)}" +
            ("（建议是否已下单待确认，请确认委托或确认未下单）" if status.get('unresolved_intents', 0) else ""))


def resolve_intent(cfg, intent_id, evidence):
    if not evidence:
        raise ValueError("确认建议未下单需要说明")
    st = load(cfg)
    items = st.setdefault("unresolved_intents", [])
    item = next((o for o in items if o["id"] == intent_id), None)
    if item is None:
        raise ValueError("未知建议")
    items.remove(item)
    st.setdefault("resolved_intents", []).append(dict(item, resolved_at=_now(), evidence=evidence))
    save(cfg, st)


def register_issued_intents(cfg, plan):
    """仅登记实际发出的主推两档；盘前情报不登记委托意图。"""
    if cfg.get("_preview") or plan.get("mode") == "premarket":
        return
    version = hashlib.sha256(json.dumps(plan.get("buys", {}), sort_keys=True, default=str).encode()).hexdigest()
    st = load(cfg)
    _known(st)
    items = st.setdefault("unresolved_intents", [])
    known = {o["id"] for o in items + st.get("resolved_intents", [])}
    known.update(o.get("intent_id") for o in st.get("submitted_orders", []))
    changed = False
    for row in plan.get("buys", {}).get("orders", []):
        for part, price_key in (("base", "base_price"), ("add", "target_price")):
            shares = row.get(f"{part}_shares", 0)
            identity = f"{version}:{row['code']}:{part}"
            if shares > 0 and identity not in known:
                items.append(_order_row(identity, row["code"], "buy", shares, row[price_key], version))
                changed = True
    if changed:
        save(cfg, st)
    return version
