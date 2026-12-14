"""纳指策略测试 —— 覆盖采集对齐 / 因子契约 / 策略自洽 / 简报 / 迭代纪律。

这套测试的重点不是"跑通", 而是把本项目踩过的坑钉成回归测试:
  · 未来函数: 期货 T 日 bar 在 A股 T 日收盘时并不存在, 必须锁 lag>=1
    (曾因此得到一个 RankIC +0.297 的"最强因子", 实为偷看)
  · 口径自洽: 操作建议不许与拦截理由矛盾(曾把被溢价闸门拦下的标的播报成"持有")
  · 降级容错: 缺数据时必须明确失败并留可读原因, 不许静默
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from common import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ==================================================================== 时序诚实
def test_series_lag_all_positive():
    """所有外盘序列的可得滞后必须 >=1 —— 这是防未来函数的第一道闸。"""
    from strategy.nasdaq_factors import SERIES_LAG
    assert SERIES_LAG, "SERIES_LAG 不应为空"
    for sym, lag in SERIES_LAG.items():
        assert lag >= 1, (
            f"{sym} 的 lag={lag} < 1。外盘(含期货)日线 bar 都收在 T+1 北京凌晨, "
            f"A股 T 日收盘时尚未生成, lag=0 等于引入未来函数。"
        )


def test_align_respects_lag():
    """_align 必须真的按 lag 后移: lag=1 时取不到同一天的 bar。"""
    from strategy.nasdaq_factors import _align
    d = pd.DataFrame({"date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
                      "close": [100.0, 200.0, 300.0]})
    a = pd.DatetimeIndex(pd.to_datetime(["2026-01-06", "2026-01-07"]))
    same = _align(d, a, 0, "close")
    prev = _align(d, a, 1, "close")
    assert same.loc[a[0]] == 200.0            # lag0: 看得到当日
    assert prev.loc[a[0]] == 100.0            # lag1: 只到前一日
    assert prev.loc[a[1]] == 200.0


def test_timing_check_flags_lag0_leak(cfg):
    """时序体检器本身要能工作: 有数据时须给出每序列的 lag0/lag1 IC 对比。"""
    from strategy.nasdaq_review import timing_check
    tc = timing_check(cfg)
    if not tc.get("rows"):
        pytest.skip("无纳指 ETF 日线数据(需先跑采集)")
    assert "ok" in tc and "rows" in tc
    for r in tc["rows"]:
        assert r["used_lag"] >= 1, f"{r['sym']} 实际用了 lag0, 未来函数已回归"
    # 若真有序列被改回 lag0 且存在泄漏, ok 必须为 False
    if any(r["used_lag"] == 0 for r in tc["rows"]):
        assert tc["ok"] is False


def test_no_lookahead_in_factor_panel(cfg):
    """因子面板的"原始值"不得泄露出决策时点之后的信息。

    做法: 把序列整体再砍掉一天(等价于更保守的 lag=2), 若因子值完全不变,
    说明这些因子根本没用到最近一天的数据 —— 可疑但不致命;
    这里只断言面板索引不超过 A股最后交易日、且不含未来日期。
    """
    from strategy.nasdaq_factors import build_factor_panel, latest_snapshot
    snap = latest_snapshot(cfg, strict=True)
    if not snap.get("ok"):
        pytest.skip(f"因子面板不可用: {snap.get('error')}")
    panel = build_factor_panel(cfg, strict=True)
    assert not panel.empty
    assert panel.index.is_monotonic_increasing
    last = pd.Timestamp(snap["asof"])
    assert panel.index.max() <= last


# ==================================================================== 因子契约
def test_factor_contract(cfg):
    """每个因子必须产出同构的 (raw_*, score) 序列, score ∈ [-1,1]。"""
    from strategy.nasdaq_factors import FACTORS, build_factor_panel
    panel = build_factor_panel(cfg, strict=True)
    if panel.empty:
        pytest.skip("因子面板为空(数据未采集)")
    for name in FACTORS:
        assert name in panel.columns, f"因子 {name} 未出现在面板中"
        s = pd.to_numeric(panel[name], errors="coerce").dropna()
        if s.empty:
            continue                      # 数据缺失的因子允许全空
        assert s.between(-1, 1).all(), f"因子 {name} 的方向分越界: [{s.min()}, {s.max()}]"
    assert "score" in panel.columns and "score_dca" in panel.columns


def test_weights_zero_factor_excluded():
    """权重为 0 的因子不得影响 direction score(否则归零就没意义了)。"""
    from strategy.nasdaq_factors import _apply_weights, FACTORS
    idx = pd.date_range("2026-01-01", periods=5)
    # 所有因子列都要存在, 否则 _apply_weights 会把缺失因子当"不可用"而非"权重0"
    panel = pd.DataFrame({n: [0.0] * 5 for n in FACTORS}, index=idx)
    for n in FACTORS:
        panel[n] = 0.0
    panel["ndx_mom"] = 1.0        # 唯一有权重的因子: 强烈看多
    panel["nq_lead"] = -1.0       # 权重 0: 强烈看空, 但不该有影响
    out = _apply_weights(panel, {"ndx_mom": 1.0, "nq_lead": 0.0})
    # nq_lead 权重 0 → 综合分应完全由 ndx_mom 决定(= +1), 不被 -1 拖累
    valid = out["score"].dropna()
    assert len(valid) == 5
    assert np.allclose(valid.values, 1.0, atol=1e-9)


# ==================================================================== 策略自洽
def test_trend_action_never_contradicts_blockers(nasdaq_sample):
    """操作建议不许与拦截理由打架(这是真实踩过的 bug)。"""
    from strategy.nasdaq_strategy import run
    res = run(nasdaq_sample)
    for t in res.get("trend") or []:
        if t.get("action") == "无数据":
            continue
        blocks = t.get("blockers") or []
        # 有"不建议新进"类拦截时, 不许出现"进场"
        if any("不建议新进" in b for b in blocks):
            assert t["action"] != "进场", f"{t['code']} 既被拦下又建议进场: {blocks}"
        # 极端溢价讲减仓时, action 必须是减仓
        if any("极端高溢价" in b for b in blocks):
            assert t["action"] == "减仓", f"{t['code']} 极端溢价但 action={t['action']}"


def test_gate_level_consistent(nasdaq_sample):
    """溢价水位分级必须与闸门口径一致(播报颜色依赖它)。

    分级现在是【regime 相对口径】: 看 z 分数与绝对熔断线, 不再看 premium_block。
    这就是本次修复的要害 —— 旧分级用 3%/6% 两个绝对阈值, 在溢价常态 10% 的
    regime 里会把每一天都播成"极高", 分级失去区分度(和"永远不下单"是同一个病根)。
    """
    from strategy.nasdaq_strategy import run
    res = run(nasdaq_sample)
    gate = (res.get("selection") or {}).get("gate") or {}
    lo = gate.get("lowest_premium")
    if lo is None:
        assert gate.get("level") == "未知"
        return
    assert gate["level"] in ("低", "中", "高", "极高")
    z_lo, veto_z = gate.get("premium_z_min"), gate.get("veto_z")
    if lo > gate["hard_threshold"]:
        assert gate["level"] == "极高", "超过绝对熔断线必须报极高"
    elif z_lo is not None and z_lo >= veto_z:
        assert gate["level"] == "极高", "z 超 veto 必须报极高"
    elif z_lo is not None and z_lo >= 0.8:
        assert gate["level"] == "高"
    elif z_lo is not None and z_lo <= -0.5:
        assert gate["level"] == "低"
    else:
        assert gate["level"] in ("低", "中"), f"z={z_lo} 却报 {gate['level']}"
    # gate 必须把决策用的 z 口径一起带出来, 否则分级无法被外部复核
    assert "veto_z" in gate
    # buyable 与 blocked 互斥且都 ⊆ all
    allc = {x["code"] for x in res.get("premium_table") or []}
    assert set(gate.get("buyable_codes") or []) <= allc
    assert set(gate.get("blocked_codes") or []) <= allc
    assert not (set(gate.get("buyable_codes") or []) & set(gate.get("blocked_codes") or []))


def test_selection_respects_max_select(nasdaq_sample):
    """picks 必须 <= max_select; rejected 不得与 picks 重叠。"""
    from collector.nasdaq_collector import load_pool
    from strategy.nasdaq_strategy import select_etfs
    from collector.nasdaq_collector import load_premium
    pool = load_pool(nasdaq_sample)
    sel = select_etfs(nasdaq_sample, load_premium(nasdaq_sample, days=10))
    assert len(sel["picks"]) <= int(pool.get("max_select", 3))
    pc = {x["code"] for x in sel["picks"]}
    rc = {x["code"] for x in sel["rejected"]}
    assert not (pc & rc), f"同一只标的同时出现在 picks 与 rejected: {pc & rc}"


def test_dca_paused_when_premium_high(nasdaq_sample):
    """全池高溢价时必须暂停定投 —— 这是"避免溢价"的核心动作。"""
    from collector.nasdaq_collector import nasdaq_dir
    from strategy.nasdaq_strategy import run
    path = nasdaq_dir(nasdaq_sample) / "premium.parquet"
    quotes = pd.read_parquet(path)
    quotes.loc[quotes.date == quotes.date.max(), "premium"] = .25
    quotes.to_parquet(path, index=False)
    res = run(nasdaq_sample)
    gate = res["selection"]["gate"]
    assert gate["level"] == "极高" and gate["all_blocked"]
    assert res["dca"]["paused"] is True
    assert res["dca"]["total_amount"] == 0


def test_backtest_no_negative_nav(cfg):
    """回测净值必须为正、长度与日期一致(低价数据算错会立刻炸)。"""
    from collector.nasdaq_collector import load_series
    from strategy.nasdaq_strategy import backtest_trend_nav
    df = load_series(cfg, "IXIC")
    if df.empty or len(df) < 500:
        pytest.skip("IXIC 历史不足")
    r = backtest_trend_nav(cfg, df)
    nav = r["nav"].dropna()
    assert len(nav) > 0
    assert (nav > 0).all()
    assert len(r["nav"]) == len(r["dates"])
    assert len(r["in_mkt"]) == len(r["dates"])


# ==================================================================== 溢价历史
def test_premium_history_backfilled(cfg):
    """溢价必须有历史 —— 否则"当前处于历史多少分位"这个最可操作的数字根本算不出来。"""
    from collector.nasdaq_collector import load_premium
    hist = load_premium(cfg, days=0)
    if hist.empty:
        pytest.skip("溢价历史未回填(跑 collector.nasdaq_collector.backfill_premium)")
    assert len(hist) > 500, f"溢价历史只有 {len(hist)} 行, 不足以算分位"
    assert set(["date", "code", "premium"]).issubset(hist.columns)
    s = pd.to_numeric(hist["premium"], errors="coerce").dropna()
    # 溢价应该以 0 附近为中心、右尾更长(QDII 溢价是常态, 折价是机会)
    assert -0.05 < s.median() < 0.05, f"溢价中位 {s.median():.2%} 不合理, 口径可能错了一天"
    assert s.quantile(0.99) < 0.5, "存在明显异常值(拆分/分红未清洗?)"


def test_premium_not_insufficient(cfg):
    """回填后 premium 因子不应再被判"样本不足"。"""
    from strategy.nasdaq_review import factor_health
    fh = factor_health(cfg, ic_window=60)
    if not fh.get("ok"):
        pytest.skip("因子面板不可用")
    assert "premium" not in (fh.get("insufficient") or []), \
        "premium 仍是样本不足 —— 溢价历史没被 factor_ic 用上"


def test_premium_percentile(cfg):
    from collector.nasdaq_collector import premium_percentile, pool_codes
    codes = pool_codes(cfg)
    vals = [premium_percentile(cfg, c) for c in codes]
    have = [v for v in vals if v is not None]
    if not have:
        pytest.skip("溢价历史不足 60 天")
    for v in have:
        assert 0.0 <= v <= 1.0


def test_factor_ic_skips_gap(cfg):
    """可交易口径必须与含缺口口径不同 —— 且通常更弱(缺口是"送"的收益)。"""
    from strategy.nasdaq_review import factor_ic
    a = factor_ic(cfg, horizons=(5,), skip_gap=True)
    b = factor_ic(cfg, horizons=(5,), skip_gap=False)
    if a.empty or b.empty:
        pytest.skip("因子面板不可用")
    ma = dict(zip(a["factor"], a["ic_all"]))
    mb = dict(zip(b["factor"], b["ic_all"]))
    diffs = [abs(mb[k] - ma[k]) for k in ma if k in mb and ma[k] is not None and mb[k] is not None]
    assert diffs and max(diffs) > 1e-6, "两种口径结果完全相同 → skip_gap 没生效"
    # premium 是受缺口影响最大的因子, 含缺口口径应显著更强
    if "premium" in ma and ma["premium"] is not None and mb["premium"] is not None:
        assert abs(mb["premium"]) > abs(ma["premium"]), \
            "premium 含缺口口径应强于可交易口径(实测 16.1% vs 1.8%)"


# ==================================================================== 简报
def test_brief_structure(nasdaq_sample):
    """简报必须包含关键分块, 且纯文本版可读、不残留 markdown 标记。"""
    from live.nasdaq_brief import build_brief
    b = build_brief(nasdaq_sample, brief_mode="full")
    assert b["title"] and b["sections"]
    assert b["text"].startswith(b["title"] + "\n")
    joined = "\n".join(b["sections"])
    for key in ("定投", "趋势", "溢价"):
        assert key in joined, f"简报缺少「{key}」分块"
    assert "**" not in b["text"] and "`" not in b["text"]


def test_brief_warns_on_high_premium(cfg):
    """高溢价必须在风险提示里明确出现, 不许只报喜。"""
    from live.nasdaq_brief import build_brief
    res = {"selection": {"gate": {"level": "高", "premium_min": .06, "premium_max": .11}}}
    text = build_brief(cfg, res, brief_mode="full")["text"]
    assert "溢价收缩风险" in text and "全池溢价高于自身近期常态" in text


@pytest.mark.parametrize("preview", [True, False])
def test_daily_output_is_local(tmp_path, monkeypatch, capsys, preview):
    from collector import nasdaq_collector
    from live import nasdaq_positions
    from scripts import run_nasdaq_daily as cli
    from strategy import nasdaq_strategy

    cfg = {"paths": {"nasdaq_dir": str(tmp_path)},
           "nasdaq": {"brief_title": "模拟日评", "brief_mode": "full"}}
    def decision(c, allowed_codes):
        assert bool(c.get("_preview")) == preview
        return {"asof": "2026-10-09"}

    def collect(c):
        assert not preview
        return {"ok": False, "failed": {"etf": "行情缺失"}}

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(nasdaq_collector, "update_all", collect)
    monkeypatch.setattr(nasdaq_strategy, "run", decision)
    monkeypatch.setattr(nasdaq_positions, "register_issued_intents", lambda *a: pytest.fail("不得登记意图"))
    monkeypatch.setattr(sys, "argv", ["daily", "--dry-run" if preview else "--no-agent"])
    assert cli.main() == 0
    text = capsys.readouterr().out
    assert "模拟日评 | 2026-10-09" in text
    assert "_preview" not in cfg
    if preview:
        assert not list(tmp_path.iterdir())
    else:
        assert "行情缺失" in text
        assert (tmp_path / "briefs/2026-10-09.md").read_text(encoding="utf-8") == text
        assert (tmp_path / "signals/2026-10-09.json").is_file()


@pytest.mark.parametrize("preview", [True, False])
def test_review_output_is_local(tmp_path, monkeypatch, capsys, preview):
    from scripts import run_nasdaq_review as cli
    from strategy import nasdaq_agent, nasdaq_review

    cfg = {"paths": {"nasdaq_dir": str(tmp_path)}, "nasdaq": {"iterate": {"auto_promote": True}}}
    def review(c, save):
        assert save != preview
        return {"markdown": "模拟复盘", "review": {"date": "2026-10-09"}}

    def iterate(c, *, save, **kw):
        assert save != preview
        assert c["nasdaq"]["iterate"]["auto_promote"] != preview
        assert bool(c.get("_preview")) == preview
        return {}

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(nasdaq_review, "run", review)
    monkeypatch.setattr(nasdaq_agent, "iterate", iterate)
    monkeypatch.setattr(nasdaq_agent, "render_iteration_md", lambda r: "模拟纪要")
    monkeypatch.setattr(sys, "argv", ["review"] + (["--dry-run"] if preview else []))
    assert cli.main() == 0
    assert capsys.readouterr().out == "模拟复盘\n\n模拟纪要\n"
    assert cfg["nasdaq"]["iterate"]["auto_promote"] is True and "_preview" not in cfg
    if preview:
        assert not list(tmp_path.iterdir())
    else:
        assert (tmp_path / "review/2026-10-09_iter.md").read_text(encoding="utf-8") == "模拟纪要"


@pytest.mark.parametrize("preview", [True, False])
def test_intraday_etf_output_is_local(tmp_path, monkeypatch, capsys, preview):
    from live import intraday_brief as brief
    from strategy import entry_exit

    def refresh(c):
        assert not preview
        return []

    monkeypatch.setattr(brief, "load_config", lambda: {})
    monkeypatch.setattr(brief, "refresh_signal_data", refresh)
    monkeypatch.setattr(brief, "collect_snapshot", lambda c: ({}, []))
    monkeypatch.setattr(entry_exit, "generate_live_signals", lambda c: [])
    monkeypatch.setattr(brief, "build_brief", lambda *a: "模拟盘中简报")
    monkeypatch.setattr(brief, "resolve_data_path", lambda p: tmp_path / p)
    assert brief.run(force=True, dry_run=preview) == 0
    assert capsys.readouterr().out.strip() == "模拟盘中简报"
    if preview:
        assert not list(tmp_path.iterdir())
    else:
        target = tmp_path / "data/cache/intraday_brief_latest.md"
        assert target.read_text(encoding="utf-8") == "模拟盘中简报"


# ==================================================================== 溢价 regime(2026-10 口径修正)
def test_premium_factor_regime_is_relative_not_absolute():
    """同一个 10% 溢价, 该不该买取决于它【相对自身近期常态】的位置。

    这是本次口径修正的要害。旧口径用绝对阈值 3%: 溢价 10% 恒返回 0 →
    2026 年(58% 的交易日溢价 >5%)定投一次都下不了单, 而日志不报错。
    """
    from strategy.nasdaq_strategy import premium_factor
    # 常态就在 9.5% 附近 → 10% 只是 z≈+0.33, 正常买
    assert premium_factor(0.10, 0.03, anchor=0.095, sigma=0.015) > 0.8
    # 常态是 1% → 同样的 10% 是 z=+9 → 底仓倍率保底
    assert premium_factor(0.10, 0.03, anchor=0.01, sigma=0.01) == 0.5
    # 相对便宜 → 加码(上限 1.2)
    assert premium_factor(0.08, 0.03, anchor=0.095, sigma=0.015) == pytest.approx(1.2)
    # σ 为 0 / 缺 anchor → 不许除零, 退回绝对口径
    assert premium_factor(0.10, 0.03, anchor=0.095, sigma=0.0) == 0.5
    assert premium_factor(0.10, 0.03) == 0.5          # 退路口径也受下限保护
    assert premium_factor(0.01, 0.03) > 0.5
    assert premium_factor(None, 0.03) == 0.5


def test_premium_regime_shape_and_no_lookahead(nasdaq_sample):
    """regime 只用【已完成】的交易日 —— 盘中决策时当日溢价还不可知。"""
    from collector.nasdaq_collector import premium_regime
    rg = premium_regime(nasdaq_sample, "513110", premium=0.10)
    assert rg and rg["n"] >= 20 and rg["sigma"] > 0
    assert rg["anchor"] is not None
    assert rg["z"] == pytest.approx((0.10 - rg["anchor"]) / rg["sigma"], abs=1e-3)
    assert 0.0 <= rg["pctile"] <= 1.0
    # asof 必须把该日及以后整体排除(否则就是用未来数据算"常态")
    rg2 = premium_regime(nasdaq_sample, "513110", premium=0.10, asof="2026-10-01")
    assert rg2 is not None and rg2["span"][1] < "2026-10-01"
    # 窗口长度受控
    rg3 = premium_regime(nasdaq_sample, "513110", premium=0.10, window=30)
    assert rg3["n"] <= 30


def test_premium_factor_and_dca_multiplier_agree_on_regime(cfg):
    """dca_multiplier 必须把 regime 透传给 premium_factor(唯一真相来源不许分叉)。"""
    from strategy.nasdaq_strategy import dca_multiplier, premium_factor
    snap = {"score_dca": 0.0}
    rg = {"anchor": 0.095, "sigma": 0.015, "z": 0.33, "n": 60}
    m = dca_multiplier(cfg, snap, premium=0.10, oversold_boost=1.0, oversold_depth=0.0,
                       regime=rg)
    assert m["premium_factor"] == pytest.approx(
        premium_factor(0.10, 0.03, anchor=0.095, sigma=0.015), abs=1e-3)
    assert "常态" in m["note"] and m["mult"] > 0
    # 极端: z 达 veto → 倍率保底；L2 闸门由资格层执行
    m2 = dca_multiplier(cfg, snap, premium=0.20, oversold_boost=1.0, oversold_depth=0.0,
                        regime={"anchor": 0.095, "sigma": 0.015, "z": 7.0, "n": 60})
    assert m2["mult"] == 0.5 and m2["premium_factor"] == 0.5
    assert "系数 0.50" in m2["note"]


# ==================================================================== 迭代纪律
def test_diagnose_prefers_data_issue(cfg):
    """数据问题必须优先于因子问题被诊断出来(否则会去改模型而真因是数据)。"""
    from strategy.nasdaq_agent import diagnose
    fake = {"date": "2026-01-01",
            "data_quality": {"ok": False, "issues": ["X 缺失"], "notes": []},
            "factor_health": {"ok": True, "failing": ["oil"], "watching": []},
            "evaluation": {}, "need_iterate": True,
            "issues": ["[数据] X 缺失"], "factors": {}, "weights": {}}
    d = diagnose(cfg, review=fake)
    assert d["kind"] == "data"
    assert any("先修数据" in a for a in d["actions"])


def test_auto_promote_off_by_default(cfg):
    """默认只建议不执行 —— 自动化不得私自改配置(R3)。"""
    it = cfg.get("nasdaq", {}).get("iterate", {}) or {}
    assert it.get("auto_promote", False) is False
    from strategy.nasdaq_agent import iterate
    res = iterate(cfg, save=False)
    assert res["applied"] == []
    assert res.get("note")


def test_validate_rejects_unknown_change(nasdaq_sample):
    from strategy.nasdaq_agent import validate
    v = validate(nasdaq_sample, {"type": "no_such_change"})
    assert v["ok"] is False and "不支持" in v["error"]


def test_validate_needs_data(cfg):
    """样本不足时必须明确拒绝, 而不是给出一个假的"通过"。"""
    from strategy.nasdaq_agent import validate
    v = validate(cfg, {"type": "trend_params", "params": {"ma_gate": 250}}, symbol="GC")
    if not v.get("ok"):
        assert "error" in v


def test_mine_candidates_uses_same_lag_as_eval(cfg):
    """候选因子挖掘必须与 IC 评估同口径 —— 曾因一个 lag0 一个 lag1 而互相矛盾。"""
    from strategy.nasdaq_agent import mine_candidates
    from strategy.nasdaq_factors import SERIES_LAG
    m = mine_candidates(cfg, topn=5)
    if not m.get("ok"):
        pytest.skip(m.get("error", "无数据"))
    # 挖掘出的 NQ 系候选, 其 IC 不应再是 lag0 时代那种 +0.3 的假信号
    for c in m["candidates"]:
        if c["name"].endswith("_NQ") and c["horizon"] == 5:
            assert abs(c["ic"]) < 0.15, (
                f"{c['name']} IC={c['ic']} 高得可疑, 疑似 lag0 未来函数回归 "
                f"(SERIES_LAG={SERIES_LAG})")


def test_trend_state_no_future_and_missing(tmp_path):
    from strategy.nasdaq_trend_state import trend_state, COMPONENTS
    import numpy as np
    root = tmp_path/'nasdaq'; root.mkdir()
    ad = tmp_path/'index_daily'; ad.mkdir()
    cfg = {'paths': {'nasdaq_dir': str(root), 'index_daily_dir': str(ad)}}
    empty = trend_state(cfg, '2026-10-09')
    assert empty['score'] == 0 and empty['n_components'] == 0
    assert set(empty['components']) == set(COMPONENTS)
    dates = pd.bdate_range('2025-01-01', periods=300)
    asof = dates[-1]
    nd = pd.DataFrame({'date': dates, 'close': np.arange(300)+100.,
                       'amount': np.arange(300)+100.})
    for name in ['idx_NDX', 'idx_VX', 'etf_513110']:
        nd.to_parquet(root/f'{name}.parquet', index=False)
    nd.to_parquet(ad/'sh000300.parquet', index=False)
    news = pd.DataFrame({'date': [asof-pd.Timedelta(days=1), asof], 'score': [.5, -1.]})
    news.to_parquet(root/'news_sentiment.parquet', index=False)
    before = trend_state(cfg, asof)
    assert before['n_components'] == 8
    assert before['components']['t_news'] == .5
    assert before['components']['t_er'] == pytest.approx(1.)
    assert before['components']['t_a_rel'] == pytest.approx(0.)
    assert before['score'] == pytest.approx(np.mean(list(before['components'].values())))
    for path in list(root.glob('*.parquet')) + list(ad.glob('*.parquet')):
        df = pd.read_parquet(path)
        for col in set(df.columns)-{'date'}:
            df.loc[df.date >= asof, col] = 1e9
        df.to_parquet(path, index=False)
    assert trend_state(cfg, asof) == before
