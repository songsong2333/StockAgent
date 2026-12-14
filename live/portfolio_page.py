"""组合研究报告的只读 Streamlit 视图。"""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from live.portfolio_brief import forward_summary


_REFRESH = "python scripts/run_portfolio.py --refresh"
_SLEEVES = {"value": "长期价值", "swing": "右侧波段"}
_SERIES = {
    "baseline": "主方案 · 样本外", "oos": "实验候选 · 样本外", "benchmark": "市场基准",
    "stress_baseline": "主方案 · 双倍费用", "stress_oos": "实验候选 · 双倍费用",
    "open_baseline": "主方案 · ETF 开盘可成交", "open_oos": "实验候选 · ETF 开盘可成交",
    "recent_baseline": "主方案 · 年报不超过 730 天",
    **_SLEEVES, "full": "主方案 · 全区间", "adaptive_full": "实验候选 · 全区间",
}
_STATES = {"enter": "入场信号", "hold": "维持", "exit": "离场信号", "watch": "观察",
           "warmup": "预热", "missing": "缺数据", "proxy": "指数代理"}


def _fmt(value, spec=".2%"):
    return "—" if pd.isna(value) else format(value, spec)


def _table(rows, columns, formats=None):
    if not rows:
        st.caption("本次报告暂无记录。")
        return
    frame = pd.DataFrame(rows).reindex(columns=list(columns))
    for key, fmt in (formats or {}).items():
        if isinstance(fmt, dict):
            frame[key] = frame[key].replace(fmt)
        else:
            frame[key] = frame[key].map(lambda v: _fmt(v, fmt))
    st.dataframe(frame.rename(columns=columns), hide_index=True, width="stretch")


def _performance(report):
    metrics = report.get("metrics") or {}
    main = metrics.get("baseline") or {}
    st.subheader("主方案 · 固定配置")
    if main:
        st.caption(f"样本外 {main['start']} 至 {main['end']} · {_fmt(main.get('years'), '.2f')} 年")
    else:
        st.info("样本外数据不足，暂时无法验证年化目标。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本外年化", _fmt(main.get("cagr")))
    c2.metric("年化目标", _fmt(report.get("target_cagr")))
    c3.metric("样本外最大回撤", _fmt(main.get("max_dd")))
    c4.metric("回撤幅度上限", _fmt(report.get("max_drawdown")))
    if report.get("verdict"):
        st.write(report["verdict"])

    experiment = report.get("experiment") or {}
    if experiment:
        candidate = metrics.get("oos") or {}
        with st.container(border=True):
            st.markdown("**实验候选 · 滚动调权**")
            st.caption(f"最近选择 {report.get('profile') or '—'} · "
                       f"样本外年化 {_fmt(candidate.get('cagr'))} · "
                       f"最大回撤 {_fmt(candidate.get('max_dd'))}")
            st.write(experiment["verdict"])
            st.write(experiment["decision"])

    if report.get("curve"):
        curve = pd.DataFrame(report["curve"])
        fig = go.Figure()
        for key, name, color in [("baseline", "主方案 · 固定配置", "#167D73"),
                                 ("portfolio", "实验候选 · 滚动调权", "#CA7917"),
                                 ("benchmark", "市场基准", "#8493A8")]:
            if key in curve and curve[key].notna().any():
                fig.add_scatter(x=curve["date"], y=curve[key], name=name, mode="lines",
                                line=dict(color=color, width=2.5 if key == "baseline" else 1.5))
        if main:
            fig.add_vrect(x0=main["start"], x1=main["end"], fillcolor="#167D73",
                          opacity=0.07, layer="below", line_width=0)
            st.caption("底色标出样本外区间。各曲线沿用报告的净值起点。")
        fig.update_layout(height=330, hovermode="x unified", yaxis_title="归一净值",
                          legend=dict(orientation="h"), margin=dict(l=0, r=8, t=10, b=0))
        st.plotly_chart(fig)

    rows = [{"label": label, **metrics[k]} for k, label in _SERIES.items() if metrics.get(k)]
    _table(rows, {"label": "评估对象", "start": "起始日", "end": "截止日", "years": "年数",
                  "cagr": "年化收益", "max_dd": "最大回撤", "total_return": "累计收益",
                  "turnover": "区间换手（倍）", "fees": "费用及滑点（元）",
                  "trades": "交易次数", "blocked": "受阻次数"},
           {"years": ".2f", "cagr": ".2%", "max_dd": ".2%", "total_return": ".2%",
            "turnover": ".2f", "fees": ",.2f"})
    st.caption("区间换手为累计买卖成交额除以期初净资产。比较时请核对各行的起止日期。")

    if report.get("annual"):
        st.markdown("**样本外逐年收益**")
        st.caption("按自然年列示区间收益。首尾年份可能不足一年，未做年化外推。")
        _table(report["annual"], {"year": "年份", "baseline": "主方案 · 固定配置",
                                  "adaptive": "实验候选 · 滚动调权", "benchmark": "市场基准"},
               {"baseline": ".2%", "adaptive": ".2%", "benchmark": ".2%"})


def _audit_view(report):
    audit = report["audit"]
    st.subheader("更换起投时间和股票池")
    st.caption(audit["warning"])
    labels = {"baseline": "固定配置", "adaptive": "调权实验"}
    summary = [dict(label=labels[key], hit=f"{row['passed']}/{row['n']}", **row)
               for key, group in audit["windows"].items() for row in group["summary"]]
    _table(summary, {"label": "方案", "months": "月数", "hit": "同时达标", "median": "年化中位数",
                     "min_cagr": "最低年化", "worst_start": "最低年化起投日", "max_dd": "最深回撤"},
           {"median": ".2%", "min_cagr": ".2%", "max_dd": ".2%"})
    horizons = sorted({s["months"] for s in summary}, reverse=True)
    if horizons:
        horizon = st.radio("投资期限（月）", horizons, horizontal=True, key="portfolio_horizon")
        fig = go.Figure()
        for key, color in (("baseline", "#167D73"), ("adaptive", "#CA7917")):
            rows = [r for r in audit["windows"][key]["rows"] if r["months"] == horizon]
            fig.add_scatter(x=[r["start"] for r in rows], y=[r["cagr"] for r in rows],
                            name=labels[key], mode="lines+markers", line=dict(color=color),
                            customdata=[[r["end"], r["max_dd"]] for r in rows],
                            hovertemplate="%{x} 至 %{customdata[0]}<br>净年化 %{y:.2%}<br>回撤 %{customdata[1]:.2%}")
        fig.add_hline(y=report["target_cagr"], line_dash="dash", line_color="#8493A8")
        fig.update_layout(height=280, xaxis_title="起投日", yaxis_tickformat=".0%",
                          yaxis_title="净年化", legend=dict(orientation="h"),
                          margin=dict(l=0, r=8, t=10, b=0))
        st.plotly_chart(fig)
    with st.expander("完整股票池、子集及逐行业剔除"):
        st.caption(audit["pools"]["warning"])
        _table(audit["pools"]["rows"], {"scenario": "情景", "pool_size": "股票数", "stock_trades": "个股成交",
               "cagr": "净年化", "max_dd": "最大回撤", "passed": "同时达标", "note": "限制"},
               {"cagr": ".2%", "max_dd": ".2%", "passed": {True: "是", False: "否", None: "证据不足"}})
    if audit.get("delay"):
        with st.expander("延迟响应信号"):
            st.caption("季度调仓日与信号一同顺延，按新的决策日计算份额，次日开盘模拟成交。")
            _table(audit["delay"], {"strategy": "方案", "delay": "额外延迟交易日", "cagr": "净年化",
                   "max_dd": "最大回撤", "trades": "成交次数", "passed": "同时达标"},
                   {"strategy": labels, "cagr": ".2%", "max_dd": ".2%", "passed": {True: "是", False: "否"}})
    if audit.get("cash"):
        _cash_audit(audit["cash"])


def _cash_audit(cash):
    with st.expander("现金转化率与股本变化"):
        st.caption(cash["warning"])
        if not cash["rows"]:
            st.info("运行 python scripts/run_portfolio.py --refresh --audit 获取合并报表。")
            return
        st.write(f"样本外能核验 {cash['covered']}/{cash['tested']} 个公司季度。"
                 f"共 {cash['quarters']} 个选股季度，覆盖差异改变 {cash['coverage_changes']} 个季度的入选名单，"
                 f"改用合并总额另外改变 {cash['method_changes']} 个季度的名单。")
        st.caption("延续原账户会继承样本外开始前的资金和仓位差异。重启列以相同本金在样本外首日从现金建仓。")
        _table(cash["rows"], {"scenario": "计算口径", "cagr": "延续年化", "max_dd": "最大回撤",
               "fresh_cagr": "重启年化", "fresh_max_dd": "重启最大回撤", "stock_trades": "个股成交", "passed": "同时达标"},
               {"cagr": ".3%", "max_dd": ".3%", "fresh_cagr": ".3%", "fresh_max_dd": ".3%",
                "passed": {True: "是", False: "否", None: "证据不足"}})
        changed = [r for r in cash["checks"] if r["original_selected"] != r["matched_selected"]
                   or r["matched_selected"] != r["aggregate_selected"]]
        if changed:
            st.caption("入选结果发生变化的公司，包含样本外开始前的季度。")
            _table(changed, {"date": "决策日", "name": "公司", "oos": "样本外", "per_share": "每股法",
                   "consolidated": "合并法", "original_selected": "原池入选", "matched_selected": "同覆盖入选",
                   "aggregate_selected": "合并法入选", "reason": "合并筛选"},
                   {"per_share": ".3f", "consolidated": ".3f"})


def _forward_view(forward):
    st.subheader("首次留档后的前瞻模拟")
    caption, notices, rows = forward_summary(forward)
    st.caption(caption)
    for notice in notices:
        st.warning(notice)
    if not rows:
        return
    columns = {"label": "模拟账户", "equity": "净资产（元）", "cash": "现金（元）"}
    if any("total_return" in row for row in rows):
        columns.update(total_return="累计收益", max_dd="最大回撤", drawdown="当前回撤")
    if any("cagr" in row for row in rows):
        columns["cagr"] = "年化收益"
    _table(rows, columns, {k: ",.2f" if k in ("equity", "cash") else ".2%"
                           for k in columns if k != "label"})
    for row in rows:
        with st.expander(f"{row['label']} · 已结算模拟持仓与最近成交"):
            if row.get("positions"):
                _table(row["positions"], {"code": "代码", "value": "市值（元）", "weight": "模拟持仓占比"},
                       {"value": ",.2f", "weight": ".2%"})
            else:
                st.caption("当前模拟账户空仓。")
            if row.get("pending"):
                st.caption("待处理的模拟调仓涉及 " + "、".join(row["pending"]) + "。")
            if row.get("last_fills"):
                _table(row["last_fills"], {"date": "成交日", "code": "代码", "side": "模拟方向",
                       "raw_open": "未复权开盘价", "amount": "金额（元）", "cost": "费用及滑点（元）"},
                       {"side": {"buy": "买入", "sell": "卖出"}, "raw_open": ".3f",
                        "amount": ",.2f", "cost": ",.2f"})


def render_portfolio():
    from agent.portfolio import latest_report

    st.title("🧭 组合研究")
    st.caption("长期价值与右侧波段 · 仅展示历史回测和模型信号，不下单、不推送。")
    try:
        report = latest_report()
        if not report:
            st.info("还没有组合报告。请在项目根目录运行以下命令。")
            st.code(_REFRESH, language="bash")
            return
        as_of = date.fromisoformat(report["as_of"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"组合报告读取失败，请检查数据后重新生成。{exc}")
        st.code(_REFRESH, language="bash")
        return

    st.caption(f"行情截至 {as_of} · 请求日期 {report.get('requested_as_of') or '—'}")
    age = (pd.Timestamp.now(tz="Asia/Shanghai").date() - as_of).days
    if age > 4:
        st.warning(f"行情已过期，距今 {age} 天。以下仅供历史复盘。")
    elif age < 0:
        st.warning("行情日期晚于今天，请核对报告日期。")
    for warning in report.get("warnings") or []:
        st.warning(warning)
    _performance(report)
    if report.get("audit"):
        _audit_view(report)
    if report.get("corrections"):
        with st.expander("成交量交叉核验"):
            _table(report["corrections"], {"code": "ETF", "date": "日期",
                   "sina_volume": "新浪原始份数", "tencent_lots": "腾讯成交手数"})
    if report.get("forward"):
        _forward_view(report["forward"])

    st.subheader("模型目标与决策依据")
    allocation, value, swing, history = st.tabs(["主方案权重", "长期价值", "右侧波段", "实验迭代记录"])
    with allocation:
        st.caption("固定配置下的目标权重按整个组合计算，不代表实际持仓。")
        _table(report.get("allocations"), {"code": "代码", "name": "名称", "sleeve": "策略",
                                           "weight": "组合权重"},
               {"sleeve": _SLEEVES, "weight": ".2%"})
    with value:
        st.caption(f"季度筛选日 {report.get('value_date') or '—'} · "
                   "现金流比率为各年每股经营现金流之和除以每股收益之和。")
        _table(report.get("value"), {"code": "代码", "name": "名称", "selected": "入选",
               "reason": "依据", "sector": "行业", "period": "报告期", "published": "披露日", "pe": "市盈率",
               "pb": "市净率", "roe": "ROE 中位数", "cash_ratio": "现金流比率", "source": "来源"},
               {"selected": {True: "是", False: "否"}, "pe": ".2f", "pb": ".2f",
                "roe": ".2%", "cash_ratio": ".2f"})
    with swing:
        st.caption("波段权重按策略内部计算，信号在收盘后生成。价格和止损线采用复权口径，不能直接用于报价。")
        _table(report.get("swing"), {"code": "代码", "name": "名称", "state": "信号",
               "weight": "波段权重", "reason": "依据", "last_bar": "有效行情日", "close": "收盘",
               "ma_fast": "短均线", "ma_slow": "长均线", "prior_high": "前期高点", "er": "趋势效率",
               "atr": "ATR", "trail": "移动止损线"}, {"state": _STATES, "weight": ".2%", "er": ".2f"})
    with history:
        st.caption("以下为滚动调权实验的训练区间和选择记录，主方案沿用固定配置。")
        rows = sorted(report.get("decisions") or [], key=lambda row: row["date"], reverse=True)
        _table(rows, {"date": "决策日", "train_start": "训练起始日", "train_end": "训练截止日",
                      "profile": "方案", "reason": "依据"})
    st.caption("在项目根目录运行以下命令更新报告。添加 --audit 可同时检验起投时间和股票池。")
    st.code(_REFRESH, language="bash")
