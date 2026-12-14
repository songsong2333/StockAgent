"""净值日期口径 —— 把踩过三次的坑固化成回归测试。

背景(本节即"为什么这些断言值得存在"):
  ① 直接拿 nav(T) 算溢价 → 未来函数(QDII 净值当时未公布)
  ② 误判 nav(D) 反映美股 D-1 → 用错了锚点
  ③ 真相: 天天基金 pingzhongdata 的日期标签比【真实估值日】早 1 天,
     导致 ② 被"看起来显著"的 corr(D-1)=+0.463 骗到。
  判别方法不是比相关性, 而是拿官方"净值日期 + 净值"逐值匹配反解偏移。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from collector.nasdaq_collector import (
    NAV_LABEL_OFFSET_DEFAULT,
    asof_align,
    detect_nav_label_offset,
    nav_true_dates,
)


def _series(pairs) -> pd.Series:
    return pd.Series([v for _, v in pairs],
                     index=pd.DatetimeIndex([d for d, _ in pairs]))


# ------------------------------------------------------------------ 标签偏移
def test_default_offset_is_one_day():
    """偏移的默认值必须与实测一致 —— 改了它等于把所有净值日判断整体挪一天。"""
    assert NAV_LABEL_OFFSET_DEFAULT == 1


def test_detect_offset_finds_one_day_shift():
    """官方净值日期 09-30 的值落在标签 09-29 上 → 偏移 = +1 天。"""
    raw = _series([("2026-09-27", 2.0), ("2026-09-29", 2.0409)])
    assert detect_nav_label_offset(raw, "2026-09-30", 2.0409) == 1


def test_detect_offset_zero_when_labels_are_true_dates():
    raw = _series([("2026-09-29", 1.5), ("2026-09-30", 2.0409)])
    assert detect_nav_label_offset(raw, "2026-09-30", 2.0409) == 0


def test_detect_offset_returns_none_when_no_value_match():
    raw = _series([("2026-09-29", 1.0)])
    assert detect_nav_label_offset(raw, "2026-09-30", 9.9999) is None


def test_detect_offset_none_safe_inputs():
    assert detect_nav_label_offset(pd.Series(dtype=float), "2026-09-30", 1.0) is None
    assert detect_nav_label_offset(_series([("2026-09-29", 1.0)]), None, 1.0) is None
    assert detect_nav_label_offset(_series([("2026-09-29", 1.0)]), "2026-09-30", None) is None


def test_nav_true_dates_shifts_index_by_default_offset():
    raw = _series([("2026-09-28", 1.0), ("2026-09-29", 2.0)])
    out = nav_true_dates(raw)
    assert list(out.index) == [pd.Timestamp("2026-09-29"), pd.Timestamp("2026-09-30")]
    assert list(out.values) == [1.0, 2.0]


def test_nav_true_dates_explicit_offset_and_ordering():
    raw = _series([("2026-09-29", 2.0), ("2026-09-28", 1.0)])   # 故意乱序
    out = nav_true_dates(raw, offset=0)
    assert list(out.index) == [pd.Timestamp("2026-09-28"), pd.Timestamp("2026-09-29")]


def test_nav_true_dates_empty_passthrough():
    empty = pd.Series(dtype=float)
    assert nav_true_dates(empty).empty


# ------------------------------------------------------------------ 日历对齐
def test_asof_align_lag0_takes_same_day():
    idx = pd.DatetimeIndex(["2026-09-30"])
    s = _series([("2026-09-29", 1.0), ("2026-09-30", 2.0)])
    assert asof_align(idx, s, lag=0).iloc[0] == pytest.approx(2.0)


def test_asof_align_lag1_excludes_same_day():
    idx = pd.DatetimeIndex(["2026-09-30"])
    s = _series([("2026-09-29", 1.0), ("2026-09-30", 2.0)])
    assert asof_align(idx, s, lag=1).iloc[0] == pytest.approx(1.0)


def test_asof_align_lag2_excludes_both():
    idx = pd.DatetimeIndex(["2026-09-30"])
    s = _series([("2026-09-28", 0.5), ("2026-09-29", 1.0), ("2026-09-30", 2.0)])
    assert asof_align(idx, s, lag=2).iloc[0] == pytest.approx(0.5)


def test_asof_align_handles_weekends_not_a_row_shift():
    """核心断言: 对齐是【按日历】的, 不是行位移。

    若实现成 "shift(1)" 行位移, A股 周一 T 会落到周日那一行; 按日历则落到周五。
    """
    s = _series([("2026-09-25", 10.0),    # 周五
                 ("2026-09-27", 20.0),    # 周日(真实估值日不会在周末, 但源数据有)
                 ("2026-09-28", 30.0)])   # 周一
    idx = pd.DatetimeIndex(["2026-09-28"])            # A股 周一
    assert asof_align(idx, s, lag=2).iloc[0] == pytest.approx(10.0)   # ≤ 周六 → 周五
    assert asof_align(idx, s, lag=1).iloc[0] == pytest.approx(20.0)   # ≤ 周日 → 周日行
    assert asof_align(idx, s, lag=0).iloc[0] == pytest.approx(30.0)   # ≤ 周一 → 周一


def test_asof_align_tolerance_returns_nan_on_big_gap():
    idx = pd.DatetimeIndex(["2026-09-30"])
    s = _series([("2026-08-01", 1.0)])
    assert pd.isna(asof_align(idx, s, lag=0, tol_days=8).iloc[0])


def test_asof_align_empty_series_all_nan():
    idx = pd.DatetimeIndex(["2026-09-30"])
    assert asof_align(idx, pd.Series(dtype=float), lag=0).isna().all()


# ------------------------------------------------------------------ 端到端口径
def test_backfill_formula_uses_two_day_published_nav_tilted_to_last_closed():
    """复现生产公式, 确认它对"真相"的误差小于旧口径。

    构造: nav(真估值日 09-29)=1.00, nav(09-30)=1.10 (即当日指数 +10%)
          A股 T=10-02 的价格 1.20, 已收盘美股场次 ≤ 10-01 → r = +10%
    真相 = px/nav(V=T-1=10-01)。这里只有 09-30 的净值, 故真相用 09-30:
      期望: 新口径 = px / (nav(V≤T-2) * (1+r_us(≤T-1)))
    """
    nav_true = _series([("2026-09-29", 1.00), ("2026-09-30", 1.10)])
    a_dates = pd.DatetimeIndex(["2026-10-02"])
    ndx_ret = _series([("2026-09-30", 0.10), ("2026-10-01", 0.00)])

    nav_avail = asof_align(a_dates, nav_true, lag=2, tol_days=25)   # ≤ 09-30 → 1.10
    r_us = asof_align(a_dates, ndx_ret, lag=0)                      # ≤ 10-02 → 0.00
    assert nav_avail.iloc[0] == pytest.approx(1.10)

    px = 1.20
    est = px / (nav_avail.iloc[0] * (1.0 + r_us.iloc[0])) - 1.0
    assert est == pytest.approx(px / 1.10 - 1.0)                    # ≈ +9.09%
    # 旧口径(nav 标签 T-1 即真估值日 T) 会少除一整段涨幅 → 系统性低估
    assert est > px / 1.10 / 1.10 - 1.0


def test_offset_does_not_change_premium_when_nav_and_price_same_day_ratio():
    """偏移只挪"净值日"的定义, 不应把净值数值本身改掉。"""
    raw = _series([("2026-09-29", 2.0409)])
    assert nav_true_dates(raw).iloc[0] == pytest.approx(2.0409)


def test_weekend_share_is_the_offset_fingerprint():
    """标签整体 -1 天的指纹: 真实估值日只在工作日 → 标签里周末占比应接近 1/5。

    这里只做一个 sanity 断言, 不依赖外部数据: 构造完美的工作日序列 + 偏移 1 天,
    周末占比必须落在 15%~25%。
    """
    biz = pd.bdate_range("2024-01-01", "2026-12-31")
    raw = pd.Series(np.arange(len(biz), dtype=float) + 100.0, index=biz)
    shifted = nav_true_dates(raw, offset=-1)          # 反向挪 → 造出"标签超前"的情形
    share = float((shifted.index.dayofweek >= 5).mean())
    assert 0.15 <= share <= 0.25
