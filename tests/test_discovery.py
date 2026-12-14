"""发现引擎单元测试(合成数据, 确定性)。"""
import sys

import numpy as np
import pandas as pd
import pytest

from strategy.discovery import (
    _pair_lead_lag, lead_lag_matrix, pairwise_corr, cluster_series,
    discover, corr_pvalue,
)


def _mk(n=120, seed=0):
    """A 领先 B 滞后 2 期(强相关); C 独立。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-31", periods=n, freq="ME")
    a = pd.Series(rng.normal(0, 0.05, n), index=dates)
    b = a.shift(2) * 0.8 + pd.Series(rng.normal(0, 0.03, n), index=dates)
    c = pd.Series(rng.normal(0, 0.05, n), index=dates)
    return pd.DataFrame({"A": a, "B": b, "C": c}).fillna(0.0)


def test_corr_pvalue_bounds():
    assert corr_pvalue(0.0, 100) > 0.9
    assert corr_pvalue(0.9, 100) < 0.001
    assert np.isnan(corr_pvalue(0.5, 2))
    assert corr_pvalue(-1.0, 2) == 0.0


def test_pair_lead_lag_detects_lag():
    df = _mk()
    lag, corr = _pair_lead_lag(df["A"], df["B"], max_lag=4)
    assert lag == 2
    assert corr > 0.5


def test_lead_lag_matrix_sign():
    df = _mk()
    ll = lead_lag_matrix(df, max_lag=4)
    assert ll["lag"].loc["A", "B"] > 0       # A 领先 B
    assert ll["lag"].loc["B", "A"] < 0


def test_cluster_groups_correlated():
    df = _mk()
    cl = cluster_series(df)
    order = cl["order"]
    # A 与 B 强相关 → 聚类排序中相邻
    assert abs(order.index("A") - order.index("B")) <= 1


def test_pairwise_corr_uses_pairwise_samples_for_fdr():
    df = pd.DataFrame({
        "A": [1, 2, 3, 4, 5, np.nan],
        "B": [3, 2, 4, 1, np.nan, np.nan],
        "C": [1, 2, np.nan, 4, 5, np.nan],
        "D": [1, 1, 1, 1, 1, np.nan],
    })
    pw = pairwise_corr(df)
    assert pw["n"] == 5
    pd.testing.assert_frame_equal(pw["corr"], df.corr())
    for matrix in (pw["p"], pw["q"]):
        pd.testing.assert_frame_equal(matrix, matrix.T)
        assert np.isnan(np.diag(matrix)).all()
        assert matrix["D"].isna().all()
    assert pw["p"].loc["A", "B"] == pytest.approx(0.6)  # 4 个共同样本
    assert pw["p"].loc["A", "C"] == 0.0
    bc = corr_pvalue(pw["corr"].loc["B", "C"], 3)
    assert pw["p"].loc["B", "C"] == pytest.approx(bc)
    # 3 对有效检验的 p 值排序为 AC、BC、AB，BC 的 BH 系数为 3/2。
    pytest.importorskip("statsmodels.stats.multitest")
    assert pw["q"].loc["B", "C"] == pytest.approx(bc * 3 / 2)


def test_pairwise_corr_falls_back_without_statsmodels(monkeypatch):
    monkeypatch.setitem(sys.modules, "statsmodels.stats.multitest", None)
    pw = pairwise_corr(_mk(), method="spearman")
    pd.testing.assert_frame_equal(pw["q"], pw["p"])


def test_discover_finds_leader():
    # A 领先 B 2 期 → discover(target=B) 应检出 A 是 B 的先行指标
    df = _mk()
    meta = {c: {"category": "x", "kind": "price"} for c in df.columns}
    names = {c: c for c in df.columns}
    res = discover("B", df, meta, names, max_lag=4)
    assert "error" not in res
    t = res["table"]
    a_row = t[t["id"] == "A"].iloc[0]
    assert a_row["best_lag"] == 2              # A 领先 B 2 期
    assert bool(a_row["leads_target"]) is True
