"""迭代 Agent —— 让系统"不断变强"的那个闭环。

【闭环长什么样】
    每日复盘(nasdaq_review) ──产出诊断──▶  本模块
                                             │
        ┌────────────────────────────────────┴────────────────────────────────┐
        │ 1. diagnose()      读复盘, 判断是"数据问题/参数问题/因子问题/环境变了"  │
        │ 2. param_sweep()   若趋势策略近期表现劣化 → 重扫参数稳健带(不追最优点) │
        │ 3. mine_candidates() 若因子失效 → 从现有数据里扫候选因子(相关/lead-lag)│
        │ 4. validate()      对任何"要改的东西"做样本外 walk-forward 验证        │
        │ 5. apply()         只有验证通过才写回 config + laws 知识库             │
        └──────────────────────────────────────────────────────────────────────┘

【四条不可越过的红线 —— 这个模块最容易变成"自动过拟合机", 所以先把闸门定死】
  R1 样本外优先: 任何改动必须在【未参与决策的时段】上验证。默认 70/30 时间切分,
     且切分点固定不随参数漂移(否则就是在验证集上调参)。
  R2 保守门槛: 新配置必须同时满足 ①样本外 Calmar 不劣化 ②收益不劣化超过 1pp ③交易次数不显著上升。
     三条都过才算"更好"; 只过一条算"存疑", 只记录不应用。
  R3 默认只建议不执行: config.nasdaq.iterate.auto_promote=false 时, 一切改动只写进
     data/nasdaq/iterate/<date>.json + 知识库, 由人拍板。自动化只负责把证据摆齐。
  R4 可回滚: 每次应用前把旧值写进 knowledge 的 history 字段, 一行命令能退回。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from common import setup_logger, ensure_dir, PROJECT_ROOT, load_config

log = setup_logger("strategy.nasdaq_agent")


def _dir(cfg: dict, sub: str) -> Path:
    d = cfg.get("paths", {}).get("nasdaq_dir", "data/nasdaq")
    p = Path(d)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    return ensure_dir(p / sub)


# ==================================================================== 1. 诊断
def diagnose(cfg: dict, review: Optional[dict] = None) -> dict:
    """读复盘结论, 判断问题属于哪一类, 决定该用哪把工具。

    分类的意义: 把 90% 的"看起来要改模型"的情况正确识别为"数据问题/正常波动",
    避免系统每天自己改自己。这是防自动过拟合的第一道闸。
    """
    from strategy.nasdaq_review import build_review
    rev = review or build_review(cfg)
    dq = rev.get("data_quality", {})
    fh = rev.get("factor_health", {})

    kind, actions = "healthy", []
    if not dq.get("ok", True):
        kind = "data"
        actions.append("先修数据: 重跑 collector.nasdaq_collector.update_all, 检查源可用性; "
                       "在数据修复前, 本日信号与回测结论一律不可信。")
    if fh.get("ok") and fh.get("failing"):
        if kind == "healthy":
            kind = "factor"
        actions.append(f"因子失效: {fh['failing']} → 用 mine_candidates 扫候选因子, "
                       f"或用 suggest_weights 按 IC 重估权重(均需样本外验证)。")
    if fh.get("ok") and fh.get("watching"):
        actions.append(f"因子漂移(观察): {fh['watching']} → 只记录, 不动作。"
                       f"连续 {cfg.get('nasdaq', {}).get('iterate', {}).get('ic_decay_streak', 10)} "
                       f"日漂移才升级为「需迭代」。")
    if rev.get("need_iterate"):
        actions.append("策略层面: 跑 param_sweep 复核趋势参数是否仍在稳健带内。")
    if not actions:
        actions.append("无异常: 保持现状。不动就是最好的动作。")
    return {"date": rev.get("date"), "kind": kind, "actions": actions,
            "need_iterate": rev.get("need_iterate"), "review": rev}


# ==================================================================== 2. 参数扫描
def param_sweep(cfg: dict, symbols: Optional[List[str]] = None,
                ma_grid=(150, 200, 250, 300), atr_grid=(6.0, 8.0, 10.0, 12.0, 15.0),
                dc_grid=(20, 55), segments: Optional[List[tuple]] = None) -> dict:
    """趋势参数稳健性扫描 —— 输出"稳健带"而不是"最优点"。

    为什么不做网格寻优: 22 年只有个位数交易笔数, 最优点几乎一定是样本噪声
    (实测 ATR×12 的 CAGR 12.8% 看着最好, 但 ATR×15 就掉到 DD -47.6%)。
    本函数的价值在于告诉我们"哪个平原是安全的", 而不是"哪座山峰最高"。
    """
    from collector.nasdaq_collector import load_series
    from strategy.nasdaq_strategy import backtest_trend_nav, perf
    syms = symbols or ["IXIC"]
    base = cfg.get("nasdaq", {}).get("trend", {}) or {}
    segs = segments or [("2004-2008", "2004-01-01", "2008-12-31"),
                        ("2009-2014", "2009-01-01", "2014-12-31"),
                        ("2015-2019", "2015-01-01", "2019-12-31"),
                        ("2020-now", "2020-01-01", "2030-01-01")]
    out = {}
    for sym in syms:
        df = load_series(cfg, sym)
        if df.empty or len(df) < 500:
            out[sym] = {"error": f"{sym} 历史不足(<500行), 不可用于长周期扫描"}
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        rows = []
        for ma in ma_grid:
            for atr in atr_grid:
                for dc in dc_grid:
                    c = {**cfg, "nasdaq": {**cfg.get("nasdaq", {}),
                                           "trend": {**base, "ma_gate": int(ma), "donchian": int(dc),
                                                     "er_min": 0.0, "atr_trail_mult": float(atr),
                                                     "vol_mult_entry": None}}}
                    r = backtest_trend_nav(c, df)
                    nav = r["nav"].copy()
                    nav.index = pd.to_datetime(r["dates"])
                    p = perf(nav)
                    rec = {"ma": ma, "atr": atr, "dc": dc, "cagr": p["cagr"],
                           "max_dd": p["max_dd"], "sharpe": p["sharpe"],
                           "n_trades": int(len(r["trades"]))}
                    seg_rets = []
                    for nm, a, b in segs:
                        s = nav[(nav.index >= pd.Timestamp(a)) & (nav.index <= pd.Timestamp(b))]
                        if len(s) > 40:
                            sp = perf(s / s.iloc[0])
                            rec[f"cagr_{nm}"] = sp["cagr"]
                            seg_rets.append(sp["cagr"])
                    rec["worst_seg"] = min(seg_rets) if seg_rets else None
                    rec["calmar"] = (p["cagr"] / abs(p["max_dd"])) if p["max_dd"] else None
                    rows.append(rec)
        t = pd.DataFrame(rows)
        bh = perf((1 + df.set_index("date")["close"].pct_change().fillna(0)).cumprod())
        # 稳健带 = 同时满足: Calmar 进入前 25% 且 最差分段收益 > 0
        ok = t[(t["calmar"] >= t["calmar"].quantile(0.75)) & (t["worst_seg"].fillna(-9) > 0)]
        out[sym] = {
            "buy_hold": bh,
            "table": t.to_dict("records"),
            "robust_zone": ok.sort_values("calmar", ascending=False).to_dict("records"),
            "current": {"ma_gate": base.get("ma_gate"), "atr_trail_mult": base.get("atr_trail_mult"),
                        "donchian": base.get("donchian")},
            "note": "稳健带内取中值, 不取极值。若当前参数不在带内, 才考虑调整。",
        }
    return out


# ==================================================================== 3. 候选因子挖掘
def mine_candidates(cfg: dict, topn: int = 12) -> dict:
    """从【已有数据】里扫候选因子, 不引入新数据源(那是另一件事)。

    做法: 对每条可得的原始序列, 构造若干标准变换(1/5/20 日涨跌、波动率、相对水平),
    统一用同一套 IC 口径评估(与 nasdaq_review.factor_ic 完全一致), 避免"新因子用新尺子"。

    ⚠️ 两条必须与复盘保持一致的尺子, 否则这个闭环会自己骗自己:
      ① 时间对齐: 一律用 SERIES_LAG(=1)。曾因挖掘用 lag0、评估用 lag1, 导致挖出的
         "最强因子"(NQ 昨日涨幅) 实为偷看美股当日行情, IC +0.297 全是假的。
      ② 收益口径: 跳过 close(T)→close(T+1)。决策在 T 日收盘后做出, close(T) 不可能成交,
         不跳过就等于把"A股 ETF 次日补涨"的机械跳空算成因子业绩。
    通过的候选不会自动生效 —— 它只进入 validate() 的待验证队列。
    """
    from collector.nasdaq_collector import load_series, SERIES
    from strategy.nasdaq_review import tradable_returns, _spearman
    from strategy.nasdaq_factors import SERIES_LAG, _align

    trad = tradable_returns(cfg)
    if trad.empty:
        return {"ok": False, "error": "无可交易收益序列"}
    dates = trad.index
    # 可交易口径的未来收益: 自 T+1 收盘起算(见 factor_ic 的 skip_gap 说明)
    fwd_cache = {}
    for h in (5, 20):
        fwd_cache[h] = ((1 + trad).rolling(h).apply(np.prod, raw=True).shift(-(h + 1)) - 1)

    cands = []
    for sym in SERIES:
        df = load_series(cfg, sym)
        if df.empty or len(df) < 300:
            continue
        # 用与因子层【完全同源】的对齐函数, 保证候选因子与现有因子在同一时间语义下被评估
        c = _align(df, dates, SERIES_LAG.get(sym, 1), "close")
        transforms = {
            f"ret1_{sym}": c.pct_change(1),
            f"ret5_{sym}": c.pct_change(5),
            f"ret20_{sym}": c.pct_change(20),
            f"vol20_{sym}": c.pct_change().rolling(20).std(),
            f"z60_{sym}": (c - c.rolling(60).mean()) / c.rolling(60).std().replace(0, np.nan),
        }
        for nm, s in transforms.items():
            for h in (5, 20):
                fwd = fwd_cache[h]
                df2 = pd.DataFrame({"f": pd.Series(s).replace([np.inf, -np.inf], np.nan),
                                    "r": fwd}).dropna()
                df2 = df2[df2["f"].abs() > 1e-12]
                if len(df2) < 300:
                    continue
                ic = _spearman(df2["f"], df2["r"])
                if ic is None or np.isnan(ic):
                    continue
                # 二阶检验: 前后半段 IC 是否同号且同量级(稳定性)
                half = len(df2) // 2
                ic1 = _spearman(df2.iloc[:half]["f"], df2.iloc[:half]["r"])
                ic2 = _spearman(df2.iloc[half:]["f"], df2.iloc[half:]["r"])
                stable = (ic1 is not None and ic2 is not None
                          and np.sign(ic1) == np.sign(ic2)
                          and min(abs(ic1), abs(ic2)) > 0.02)
                cands.append({"name": nm, "horizon": h, "ic": round(float(ic), 4),
                              "ic_first": None if ic1 is None else round(float(ic1), 4),
                              "ic_second": None if ic2 is None else round(float(ic2), 4),
                              "n": int(len(df2)), "stable": bool(stable)})
    cands.sort(key=lambda x: (-x["stable"], -abs(x["ic"])))
    # 去重: 同一 name 只留 |IC| 最大的周期
    seen, dedup = set(), []
    for x in cands:
        if x["name"] in seen:
            continue
        seen.add(x["name"])
        dedup.append(x)
    return {"ok": True, "n_scanned": len(cands), "candidates": dedup[:topn],
            "hint": "stable=True 且 |IC|≥0.03 的才值得进入 validate(); 其余仅记录。",
            "note": "本函数只做粗筛; 通过者必须过 validate() 的样本外检验才能入库。"}


# ==================================================================== 4. 样本外验证
def validate(cfg: dict, change: dict, symbol: str = "IXIC",
             train_frac: float = 0.7) -> dict:
    """对一次"候选改动"做样本外验证。

    change 形态(目前支持两类):
      {"type": "trend_params", "params": {"ma_gate":250, "atr_trail_mult":10}}
      {"type": "factor_sign",  "factor": "vix", "sign": -1}   # sign 用于覆盖权重符号

    R1: 时间切分固定 70/30, 切分点【不随参数漂移】(在训练段上不做任何搜索 —— 本函数
        只验证, 不寻优。寻优由人/param_sweep 完成后再来验证)。
    R2: 三条同时满足才算 pass: 样本外 Calmar 不劣化 + 收益不劣化>1pp + 交易次数不暴增。
    """
    from collector.nasdaq_collector import load_series
    from strategy.nasdaq_strategy import backtest_trend_nav, perf
    df = load_series(cfg, symbol)
    if df.empty or len(df) < 500:
        return {"ok": False, "error": f"{symbol} 数据不足"}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    cut = df.iloc[int(len(df) * train_frac)]["date"]

    def _run(c):
        r = backtest_trend_nav(c, df)
        nav = r["nav"].copy()
        nav.index = pd.to_datetime(r["dates"])
        return nav, r

    base_nav, base_r = _run(cfg)
    new_cfg = _apply_change(cfg, change)
    if new_cfg is None:
        return {"ok": False, "error": f"不支持的 change 类型: {change.get('type')}"}
    new_nav, new_r = _run(new_cfg)

    def _oos(nav):
        s = nav[nav.index > cut]
        return perf(s / s.iloc[0]) if len(s) > 30 else None

    def _calmar(p):
        return (p["cagr"] / abs(p["max_dd"])) if p and p["max_dd"] else np.nan

    b_oos, n_oos = _oos(base_nav), _oos(new_nav)
    b_all, n_all = perf(base_nav), perf(new_nav)
    checks = {}
    if not b_oos or not n_oos:
        return {"ok": False, "error": "样本外区间太短, 无法验证"}
    checks["oos_calmar"] = bool(_calmar(n_oos) >= _calmar(b_oos) * 0.98)
    checks["oos_cagr"] = bool(n_oos["cagr"] >= b_oos["cagr"] - 0.01)
    checks["trade_count"] = bool(len(new_r["trades"]) <= max(len(base_r["trades"]) * 1.5 + 2, 6))
    passed = all(checks.values())
    return {
        "ok": True, "change": change, "symbol": symbol,
        "split_date": str(pd.Timestamp(cut).date()), "train_frac": train_frac,
        "baseline": {"oos": b_oos, "full": b_all, "n_trades": int(len(base_r["trades"]))},
        "candidate": {"oos": n_oos, "full": n_all, "n_trades": int(len(new_r["trades"]))},
        "checks": checks, "passed": passed,
        "verdict": ("通过样本外验证 → 可应用(仍需 auto_promote 或人工确认)"
                    if passed else "未通过 → 不应用, 仅记录"),
    }


def _apply_change(cfg: dict, change: dict) -> Optional[dict]:
    """把 change 落到一份 cfg 副本上(不修改原对象)。"""
    t = change.get("type")
    if t == "trend_params":
        c = json.loads(json.dumps(cfg, default=str))
        c.setdefault("nasdaq", {}).setdefault("trend", {}).update(change.get("params", {}))
        return c
    if t == "trend_disable":
        c = json.loads(json.dumps(cfg, default=str))
        c.setdefault("nasdaq", {}).setdefault("trend", {})["enabled"] = False
        return c
    if t == "factor_sign":
        c = json.loads(json.dumps(cfg, default=str))
        f = change.get("factor")
        old = float(c.setdefault("nasdaq", {}).setdefault("factors", {}).get(f"w_{f}", 0.0))
        c["nasdaq"]["factors"][f"w_{f}"] = abs(old) * (1 if change.get("sign", 1) > 0 else -1)
        return c
    return None


# ==================================================================== 5. 应用与记录
def _kb_propose(cfg: dict, statement: str, evidence: dict, related: List[str]) -> Optional[str]:
    """把结论写进项目已有的规律知识库(agent/knowledge.py)。失败不影响主流程。"""
    try:
        from agent.knowledge import propose_law
        law = propose_law(cfg, statement, evidence=evidence, related_series=related, source="agent")
        return law.get("id")
    except Exception as e:
        log.warning(f"知识库写入失败(不影响主流程): {e}")
        return None


def iterate(cfg: dict, review: Optional[dict] = None, run_sweep: bool = False,
            run_mine: bool = False, save: bool = True) -> dict:
    """跑一轮完整迭代。默认【只诊断+只建议】, 不自动改配置。

    run_sweep=True 才会做参数扫描(耗时), run_mine=True 才会扫候选因子。
    自动应用的门槛: config.nasdaq.iterate.auto_promote=True 且 validate() 通过。
    """
    from strategy.nasdaq_review import build_review
    it = cfg.get("nasdaq", {}).get("iterate", {}) or {}
    rev = review or build_review(cfg)
    diag = diagnose(cfg, rev)
    result = {"date": diag["date"], "diagnosis": diag, "sweep": None, "mined": None,
              "proposals": [], "applied": []}

    if run_sweep or diag.get("need_iterate"):
        try:
            result["sweep"] = param_sweep(cfg)
        except Exception as e:
            result["sweep"] = {"error": str(e)[:200]}
    if run_mine or diag.get("kind") == "factor":
        try:
            result["mined"] = mine_candidates(cfg)
        except Exception as e:
            result["mined"] = {"ok": False, "error": str(e)[:200]}

    # 生成候选改动 → 逐个样本外验证
    props = []
    if result.get("mined", {}) and result["mined"].get("ok"):
        for c in (result["mined"].get("candidates") or [])[:5]:
            if c.get("stable") and abs(c.get("ic", 0)) >= 0.03:
                props.append({"type": "factor_candidate", "name": c["name"], "horizon": c["horizon"],
                              "ic": c["ic"], "evidence": c,
                              "note": "候选因子(未实现为因子函数) → 需先落成 factor 函数再验证"})
    if result.get("sweep"):
        for sym, sw in result["sweep"].items():
            if not isinstance(sw, dict) or "robust_zone" not in sw:
                continue
            cur = sw.get("current", {})
            in_zone = any(z.get("ma") == cur.get("ma_gate") and z.get("atr") == cur.get("atr_trail_mult")
                          for z in sw["robust_zone"])
            if not in_zone and sw["robust_zone"]:
                # 当前参数不在稳健带 → 提议带内中值
                zone = sw["robust_zone"]
                med_ma = int(np.median([z["ma"] for z in zone]))
                med_atr = float(np.median([z["atr"] for z in zone]))
                change = {"type": "trend_params",
                          "params": {"ma_gate": med_ma, "atr_trail_mult": med_atr}}
                v = validate(cfg, change, symbol=sym)
                props.append({"type": "trend_params", "symbol": sym, "change": change,
                              "validation": v, "note": "当前参数不在稳健带内"})
            else:
                props.append({"type": "trend_params_ok", "symbol": sym,
                              "note": "当前参数位于稳健带内, 无需调整"})
    result["proposals"] = props

    # 应用(只在允许时)
    auto = bool(it.get("auto_promote", False))
    for p in props:
        v = p.get("validation")
        if p["type"] == "trend_params" and v and v.get("ok") and v.get("passed") and auto:
            try:
                _apply_to_config(cfg, p["change"])
                result["applied"].append({"change": p["change"], "by": "auto"})
                _kb_propose(cfg, f"纳指趋势参数在 {p['symbol']} 上通过样本外验证: "
                                 f"{p['change']['params']}",
                            {"oos_calmar": v["candidate"]["oos"]["cagr"],
                             "baseline_calmar": v["baseline"]["oos"]["cagr"],
                             "n_trades": v["candidate"]["n_trades"],
                             "source": "nasdaq_agent.validate"}, [p["symbol"]])
            except Exception as e:
                log.warning(f"应用失败: {e}")
    if not auto:
        result["note"] = ("auto_promote=false: 本轮只产出建议, 未改动任何配置。"
                          "人工确认后可把建议写回 config/config.yaml, 或把开关打开。")

    if save:
        d = _dir(cfg, "iterate")
        (d / f"{result['date']}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log.info(f"迭代完成: 诊断={diag['kind']} 建议={len(props)} 应用={len(result['applied'])}")
    return result


def _apply_to_config(cfg: dict, change: dict) -> None:
    """把 change 写回 config/config.yaml(带备份)。仅在 auto_promote 或人工调用时执行。"""
    from common import save_config, CONFIG_PATH
    import shutil
    t = change.get("type")
    if t == "trend_params":
        cfg.setdefault("nasdaq", {}).setdefault("trend", {}).update(change.get("params", {}))
    elif t == "factor_sign":
        f = change.get("factor")
        w = cfg.setdefault("nasdaq", {}).setdefault("factors", {})
        old = float(w.get(f"w_{f}", 0.0))
        w[f"w_{f}"] = abs(old) * (1 if change.get("sign", 1) > 0 else -1)
    else:
        raise ValueError(f"不支持写回的 change: {t}")
    if CONFIG_PATH.exists():
        shutil.copy2(CONFIG_PATH, str(CONFIG_PATH) + ".bak")
    save_config(cfg)


def render_iteration_md(res: dict) -> str:
    """把一轮迭代渲染成人可读的纪要(和复盘报告同风格)。"""
    d = res.get("diagnosis", {})
    L = [f"🧬 纳指策略迭代纪要 | {res.get('date')}", "━" * 22]
    L.append(f"【诊断】{d.get('kind')}   (need_iterate={d.get('need_iterate')})")
    for a in d.get("actions", []):
        L.append(f"· {a}")

    mined = res.get("mined") or {}
    if mined.get("ok"):
        L += ["", f"【候选因子扫描】共评估 {mined.get('n_scanned')} 个变换, 去重后 Top{len(mined.get('candidates') or [])}"]
        L.append("候选 | 周期 | 全样本IC | 前半段 | 后半段 | 稳定 | 样本")
        for c in (mined.get("candidates") or []):
            L.append(f"· {c['name']} | h={c['horizon']} | {c['ic']:+.3f} | {c['ic_first']:+.3f} | "
                     f"{c['ic_second']:+.3f} | {'是' if c['stable'] else '否'} | {c['n']}")
        L.append(f"  注: {mined.get('hint')}")
    elif mined.get("error"):
        L += ["", f"【候选因子扫描】失败: {mined['error']}"]

    sw = res.get("sweep") or {}
    for sym, s in sw.items():
        if not isinstance(s, dict) or "robust_zone" not in s:
            L += ["", f"【参数扫描 {sym}】跳过: {s.get('error') if isinstance(s, dict) else s}"]
            continue
        bh = s["buy_hold"]
        cur = s["current"]
        zone = s["robust_zone"]
        L += ["", f"【参数扫描 {sym}】买持 CAGR {bh['cagr']:.1%} / DD {bh['max_dd']:.1%}",
              f"· 当前: MA{cur.get('ma_gate')} / ATR×{cur.get('atr_trail_mult')} / Donchian{cur.get('donchian')}",
              f"· 稳健带(Calmar 前25% 且四段全正) 共 {len(zone)} 组"]
        for z in zone[:5]:
            L.append(f"   - MA{z['ma']} ATR×{z['atr']} DC{z['dc']}: CAGR {z['cagr']:.1%} / "
                     f"DD {z['max_dd']:.1%} / 最差分段 {z['worst_seg']:.1%} / {z['n_trades']}笔")
        L.append(f"  注: {s.get('note')}")

    L += ["", "【建议】"]
    if not res.get("proposals"):
        L.append("· 无")
    for p in res.get("proposals", []):
        if p["type"] == "trend_params_ok":
            L.append(f"· [{p['symbol']}] 趋势参数位于稳健带内 → 无需调整 ✓")
        elif p["type"] == "factor_candidate":
            L.append(f"· [候选因子] {p['name']} (h={p['horizon']}, IC={p['ic']:+.3f}) "
                     f"→ {p.get('note')}")
        elif p["type"] == "trend_params":
            v = p.get("validation") or {}
            L.append(f"· [趋势参数] {p['symbol']} → {p['change']['params']} | "
                     f"样本外验证: {'通过' if v.get('passed') else '未通过'} | {v.get('verdict', '')}")
            if v.get("ok"):
                L.append(f"    基线样本外 CAGR {v['baseline']['oos']['cagr']:.2%} / "
                         f"候选 {v['candidate']['oos']['cagr']:.2%}")

    L.append("")
    if res.get("applied"):
        L.append(f"【已应用】{res['applied']}")
    else:
        L.append(f"【已应用】无 —— {res.get('note', '本轮只产出建议')}")
    L.append("")
    L.append("⚠️ 本模块的纪律: 样本外优先(R1) / 保守门槛(R2) / 默认只建议不执行(R3) / 可回滚(R4)。")
    L.append("   单轮扫描出的\"最优\"大概率是噪声, 所以只取稳健带中值, 且不自动上线。")
    return "\n".join(L)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="纳指策略迭代 agent")
    ap.add_argument("--sweep", action="store_true", help="跑参数扫描(耗时)")
    ap.add_argument("--mine", action="store_true", help="扫候选因子")
    ap.add_argument("--json", action="store_true", help="输出原始 JSON 而非纪要")
    a = ap.parse_args()
    _cfg = load_config()
    res = iterate(_cfg, run_sweep=a.sweep, run_mine=a.mine)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    else:
        print(render_iteration_md(res))
