"""模型训练共用的个股时序特征、未来收益标签和 Ridge 回归。"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 5  # 预测未来5个交易日

# 时序特征(该股自己的滞后指标)
TS_FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
    "close_over_ma5", "close_over_ma20", "close_over_ma60", "ma5_over_ma20",
    "rsi14", "vol20", "vol_ratio", "atr_ratio", "range_pos60", "dist_ma20",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).rolling(n).mean()
    down = (-diff.clip(upper=0)).rolling(n).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_ts_dataset(df: pd.DataFrame, horizon: int = HORIZON):
    """构造时序特征矩阵 + 未来N日收益标签。返回 (增强后的df, 特征列)。"""
    d = df.copy()
    c = d["close"]
    # 滞后收益
    for n in (1, 2, 3, 5, 10, 20):
        d[f"ret_{n}"] = c.pct_change(n)
    # 均线比
    ma5, ma20, ma60 = c.rolling(5).mean(), c.rolling(20).mean(), c.rolling(60).mean()
    d["close_over_ma5"] = c / ma5 - 1
    d["close_over_ma20"] = c / ma20 - 1
    d["close_over_ma60"] = c / ma60 - 1
    d["ma5_over_ma20"] = ma5 / ma20 - 1
    # RSI / 波动 / ATR / 量能 / 位置
    d["rsi14"] = _rsi(c, 14)
    d["vol20"] = d["ret_1"].rolling(20).std()
    d["vol_ratio"] = d["volume"].rolling(20).mean() / d["volume"].rolling(60).mean() - 1
    tr = pd.concat([(d["high"] - d["low"]),
                    (d["high"] - c.shift(1)).abs(),
                    (d["low"] - c.shift(1)).abs()], axis=1).max(axis=1)
    d["atr_ratio"] = tr.rolling(14).mean() / c
    hi60, lo60 = c.rolling(60).max(), c.rolling(60).min()
    d["range_pos60"] = (c - lo60) / (hi60 - lo60)
    d["dist_ma20"] = d["close_over_ma20"]  # 保留已训练模型的特征列顺序
    # 标签: 未来 horizon 日收益
    d["fwd_ret"] = c.shift(-horizon) / c - 1
    # 清洗: inf -> nan, 极端值裁剪, 避免数值溢出污染回归
    for f in TS_FEATURES:
        d[f] = d[f].replace([np.inf, -np.inf], np.nan)
        # 用百分位裁剪极端值(仅对有限值)
        finite = d[f].dropna()
        if len(finite) > 10:
            lo, hi = finite.quantile(0.001), finite.quantile(0.999)
            d[f] = d[f].clip(lower=lo, upper=hi)
    return d, TS_FEATURES


# ===================== Ridge (闭式解, numpy) =====================
def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> dict:
    """标准化 + Ridge 闭式解。返回 {mu, sigma, w, lam}。"""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    Xs = (X - mu) / sigma
    # 增广偏置项
    Xa = np.hstack([Xs, np.ones((Xs.shape[0], 1))])
    n = Xa.shape[1]
    reg = lam * np.eye(n)
    reg[-1, -1] = 0.0  # 不正则化偏置
    w = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    return {"mu": mu, "sigma": sigma, "w": w, "lam": lam}


def ridge_predict(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Xs = (X - model["mu"]) / model["sigma"]
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)  # 缺失填0(=标准化后均值)
    Xs = np.clip(Xs, -10, 10)  # 防溢出
    Xa = np.hstack([Xs, np.ones((Xs.shape[0], 1))])
    return Xa @ model["w"]
