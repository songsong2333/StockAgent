"""把组合研究的模型目标权重变化翻成每日「加仓/减仓」建议。只读报告, 不下单、不改参数。

口径边界(必须遵守):
  · 建议的相对基准是【模型目标权重的变化】, 不是用户真实账户持仓 —— 模型目标不代表真实持仓。
  · 无变化时不编动作, 只给「离触发还差多少」。动作阈值 1e-6, 模型权重本身是离散档位。
  · RSI 的 70/30 只是观察区间, 不构成本模块的动作依据(见 SKILL.md)。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# 动作阈值: 权重是 0.06 这类离散档位, 任何真实调整都远大于它
TOL = 1e-6


def run_dir_for(directory, report: dict):
    """只匹配已发布报告，避免混用同日的历史回放或其他参数实验。"""
    base = Path(directory) / "runs"
    for path in base.glob(f"{report['as_of']}-*/report.json"):
        if json.loads(path.read_text(encoding="utf-8")) == report:
            return path.parent
    return None


def target_table(run_dir) -> pd.DataFrame:
    """读取该次运行的逐日目标权重表(行=交易日, 列=代码)。缺文件时返回空表。"""
    path = run_dir / "targets.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def target_delta(frame: pd.DataFrame, as_of: str | None = None) -> dict:
    """当前目标 vs 最近一次发生变化的交易日目标。

    返回 unchanged_sessions = 目标保持不变的交易日数(当日变化记 0), changed_on = 变化日。
    """
    if frame.empty:
        return {"as_of": None, "changed_on": None, "unchanged_sessions": None,
                "moves": [], "current": {}}
    day = pd.Timestamp(as_of) if as_of else frame.index[-1]
    history = frame.loc[:day]
    current = history.iloc[-1]
    moved = history[(history.sub(current).abs() > TOL).any(axis=1)]
    if moved.empty:
        # 历史上从未变化过: 没有"变化日"可言, 不能拿首日冒充, 也不算动作
        changed_on, unchanged, previous = None, len(history) - 1, current
    else:
        # 最后一条与当前不同的行 = 变化发生的前一交易日; 变化日取它的下一个交易日
        before = history.index.get_loc(moved.index[-1])
        changed_on = history.index[before + 1]
        unchanged = len(history) - 1 - (before + 1)
        previous = history.iloc[before]

    moves = []
    for code in history.columns:
        old, new = float(previous[code]), float(current[code])
        if abs(new - old) <= TOL:
            continue
        if old <= TOL:
            action = "新进"
        elif new <= TOL:
            action = "清仓"
        else:
            action = "加仓" if new > old else "减仓"
        moves.append({"code": str(code), "from": old, "to": new, "delta": new - old,
                      "action": action})
    moves.sort(key=lambda m: -abs(m["delta"]))
    return {"as_of": str(history.index[-1].date()), "changed_on":
            None if changed_on is None else str(changed_on.date()),
            "unchanged_sessions": unchanged, "moves": moves,
            "current": {str(c): float(v) for c, v in current.items() if abs(float(v)) > TOL}}


def swing_gap(row: dict, er_min: float) -> dict:
    """单只 ETF 距波段入场条件的差距。只做算术, 不给方向判断。"""
    close = float(row.get("close") or 0.0)
    prior_high = row.get("prior_high")
    ma_fast, ma_slow = row.get("ma_fast"), row.get("ma_slow")
    out = {"code": str(row["code"]), "name": row.get("name", ""), "holding": float(row.get("weight") or 0) > 0,
           "close": close, "er": row.get("er"), "er_gap": None,
           "break_gap": None, "trend_ok": None}
    if prior_high and close:
        # 还需上涨多少才站上 20 日突破位
        out["break_gap"] = float(prior_high) / close - 1
    if isinstance(out["er"], (int, float)):
        out["er_gap"] = er_min - float(out["er"])
    if ma_fast is not None and ma_slow is not None:
        out["trend_ok"] = float(ma_fast) > float(ma_slow)
    return out


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%"


def _weight(x: float) -> str:
    return f"{x * 100:.0f}%"


def _money(delta: float, capital: float) -> str:
    amount = abs(delta) * capital
    return f"{amount / 10000:,.1f} 万元"


def render_title(delta: dict) -> str:
    day = (delta.get("as_of") or "??")[5:]
    if not is_fresh(delta):
        return f"组合建议 {day} · 无调仓"
    lead = "、".join(f"{m['action']}{m['code']}" for m in delta["moves"][:2])
    return f"组合建议 {day} · {lead}"


def is_fresh(delta: dict) -> bool:
    """目标是否在最新行情日当天才变化。隔了几十天的旧变化不能报成"今日动作"。"""
    return bool(delta.get("moves")) and delta.get("unchanged_sessions") == 0


def render(report: dict, delta: dict, swing: list, rsi_rows: list,
           capital: float, er_min: float) -> str:
    """生成 Server酱 的 markdown 正文。数字口径全部注明来源日。"""
    day = report.get("as_of") or delta.get("as_of")
    lines = []

    # ---- 结论
    if is_fresh(delta):
        head = "；".join(
            f"{m['action']} {m['code']} {_weight(m['from'])}→{_weight(m['to'])}"
            f"（{_pct(m['delta'])}，按 {capital / 10000:,.0f} 万本金约 {_money(m['delta'], capital)}）"
            for m in delta["moves"])
        lines += [f"## 今日动作：{len(delta['moves'])} 项", "", head, ""]
    else:
        since = f"自 {delta['changed_on']} 起已 {delta['unchanged_sessions']} 个交易日未变" \
            if delta.get("changed_on") else "全部历史未变"
        lines += ["## 今日动作：无调仓", "", f"模型目标权重{since}。", ""]
        if delta["moves"]:
            # 旧变化单独说清日期, 不能当成今天的指令
            old = "；".join(f"{m['action']} {m['code']} {_weight(m['from'])}→{_weight(m['to'])}"
                           for m in delta["moves"])
            lines += [f"最近一次变化是 {delta['changed_on']}（{delta['unchanged_sessions']} 个交易日前）："
                      f"{old}。这是历史动作，不是今天发出的。", ""]

    lines += [f"行情日 {day}。模型目标是收盘后生成的，按下一交易日开盘执行（模拟口径）。", ""]

    # ---- 目标权重
    names = {a["code"]: a.get("name") or a["code"] for a in report.get("allocations") or []}
    lines += ["## 目标权重", ""]
    for code, weight in sorted(delta["current"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- {code} {names.get(code, '')} {_weight(weight)}")
    cash = 1 - sum(delta["current"].values())
    if cash > 1e-6:
        lines.append(f"- 现金 {_weight(cash)}")
    lines.append("")

    # ---- 为什么这次没有新动作
    lines += ["## 触发条件进度", ""]
    value_date = report.get("value_date")
    if value_date:
        age = (pd.Timestamp(day) - pd.Timestamp(value_date)).days
        quarter = f"{pd.Timestamp(value_date).year} 年 {(pd.Timestamp(value_date).month - 1) // 3 + 1} 季度"
        lines.append(f"- 个股与红利仓按季度首个交易日筛选。上次筛选 {value_date}（{quarter}，已 {age} 天），"
                     f"下一次为下个季度首个交易日。")
    if report.get("decisions"):
        last = report["decisions"][-1]
        lines.append(f"- 年度预算方案 {last['date']} 定为「{last['profile']}」，"
                     f"每年首个交易日才复核一次。")
    swing = [s for s in swing if not s["holding"]]
    if swing:
        lines += [f"- 波段仓 {len(swing)} 只未持有 ETF 的入场条件（需同时满足：收盘突破 20 日高点、"
                  f"20 日均线在 60 日之上、趋势效率 ER ≥ {er_min:.2f}）："]
        for s in swing:
            bits = []
            if s["break_gap"] is not None:
                bits.append(f"收盘 {s['close']:.3f}，需 {_pct(s['break_gap'])} 站上突破位")
            if s["er_gap"] is not None and s["er_gap"] > 0:
                bits.append(f"ER {s['er']:.3f} 还差 {s['er_gap']:.3f}")
            if s["trend_ok"] is False:
                bits.append("20 日均线仍在 60 日之下")
            lines.append(f"  - {s['name']}（{s['code']}）：" + "；".join(bits or ["条件未达"]))
    lines.append("")

    # ---- RSI 观察
    held = {r["code"]: r for r in rsi_rows if r.get("code") in delta["current"]}
    if held:
        lines += ["## RSI(14) 观察（不构成动作）", ""]
        for code, row in held.items():
            if row.get("rsi") is None:
                lines.append(f"- {code} {row.get('name', '')} 复权数据不足，不补数。")
                continue
            note = {"超买": "，>70 属观察区", "超卖": "，<30 属观察区"}.get(row["state"], "")
            lines.append(f"- {code} {row.get('name', '')} 收 {row['price']:.2f}，"
                         f"RSI {row['rsi']:.1f} {row['state']}{note}")
        lines.append("")

    # ---- 诚实边界
    lines += ["## 口径", "",
              "- 建议只相对模型目标权重，**不代表你的真实持仓**，也不含你的成本与税费。",
              "- 目标是收盘后的模型结果，历史样本外通过不等于未来收益；研究观察不是实盘业绩。"]
    if report.get("problems"):
        lines.append("- 本次运行有未解决问题：" + "；".join(report["problems"]))
    lines.append("")
    return "\n".join(lines)
