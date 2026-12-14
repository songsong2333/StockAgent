"""为本地阅读导出知识库摘要，不更改来源、预测或核验。"""
from html import escape
import re
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.parse import quote

from agent.research_memory import lookup, progress


def _text(value):
    return re.sub(r'([\\\[\]*_`|])', r'\\\1', escape(str(value), quote=False))


def _link(row):
    return f"[{_text(row['publisher'])} · {row['published']}]({quote(row['url'], safe=':/%?=&,#+')})"


def export_digest(root):
    state = progress(root)
    current = state.get("last_run") or {}
    counts = state["counts"]
    lines = ["# 每日金融研究", "",
             "最近检索日为 " + current.get("date", "尚无记录") + "。最新行情日为 " +
             (current.get("market", {}).get("market_date") or "待核验") + "。",
             "", "## 证据与进度", "",
             f"已索引 {counts.get('report', 0)} 篇研报、{counts.get('news', 0)} 条新闻、"
             f"{counts.get('filing', 0)} 份公告及财报。目录收录不代表已阅读全文。",
             f"共 {counts.get('fact', 0)} 条事实、{counts.get('view', 0)} 条观点、"
             f"{counts.get('hypothesis', 0)} 个假设。"]
    if current.get("rsi_states"):
        lines += ["", "收盘 RSI(14) 分布为" + "、".join(
            f"{key} {n} 只" for key, n in current["rsi_states"].items()) + "。"]
    if current.get("errors"):
        lines += ["", "本轮未完整更新的项目包括 " + "、".join(current["errors"]) + "。"]
    if any(x.get("truncated") for x in current.get("coverage", {}).get("sources", {}).values()):
        lines += ["", "本轮部分目录有分页或数量上限，不代表覆盖全部市场。"]
    for kind, label in [("fact", "已核实事实"), ("view", "观点与反证"), ("hypothesis", "假设与复盘")]:
        lines.extend(["", "## " + label, ""])
        notes = lookup(root, kind=kind, limit=8)["notes"]
        for note in notes:
            lines += [f"**{note['code'] or '市场'} · {note['created'][:10]}**　{_text(note['claim'])}", ""]
            if note["counter"]:
                lines += ["- " + _text(note["counter"])]
            if kind == "hypothesis":
                out = note["outcome"]
                if out:
                    lines += [f"- {out['start']} 至 {out['end']} 相对基准超额收益 {out['excess']:+.2%}，"
                              + ("命中。" if out["hit"] else "未命中。")]
                else:
                    lines += [f"- 待核验，期限为 {note['horizon']} 个交易日，基准为 {note['benchmark']}。"]
            if note["revises"]:
                lines += [f"- 补充或更正原笔记 `{note['revises']}`。"]
            lines += ["- 来源 " + " · ".join(_link(src) for src in note["sources"]), ""]
        if not notes:
            lines += ["暂无记录。"]
    lines += ["", "假设按首次记录日以后的行情核验，未扣交易成本。研究笔记不直接参与调仓。", ""]
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as f:
        f.write("\n".join(lines))
    dest = root / "latest.md"
    Path(f.name).replace(dest)
    return str(dest)
