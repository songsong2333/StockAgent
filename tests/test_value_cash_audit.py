"""合并总额仅按当日可见版本和原筛选相同的报告期检验。"""
import pandas as pd
import pytest

from strategy.value_cash_audit import compare_scores


DAY = pd.Timestamp("2024-04-02")
PARAMS = dict(report_years=3, min_roe=.1, max_pb=4, max_pe=22, min_cash_ratio=.8)


def _scores():
    row = dict(code="300502", period="2023-12-31", published="2024-03-06",
               window_publications=["2022-03-06", "2023-03-06", "2024-03-06"],
               cash_ratio=1.27, roe=.12, pb=3., pe=20., score=.17, name="样例", selected=False)
    return {DAY: (["515180"], [row])}


def _totals():
    return pd.DataFrame([
        dict(code="300502", period=pd.Timestamp(y, 12, 31), published=pd.Timestamp(y+1, 3, 6),
             operating_cash=op, net_profit=p, parent_profit=.9*p)
        for y, op, p in [(2020, 100, 90), (2021, 80, 100), (2022, 50, 100), (2023, 108, 100)]
    ])


def test_same_years_no_fallback_and_no_double_counting():
    scores = _scores()
    old, new, rows = compare_scores(scores, _totals(), PARAMS)
    assert old[DAY][1][0]["score"] == .17
    assert new[DAY][1][0]["cash_ratio"] == pytest.approx(238 / 300)
    assert rows[0]["net_profit"] == 300 and rows[0]["parent_profit"] == 270
    assert "score" not in new[DAY][1][0]
    assert scores == _scores()
    missing = _totals().drop(index=2)  # 不得用 2020 年补齐 2021~2023
    old, new, rows = compare_scores(scores, missing, PARAMS)
    assert not old[DAY][1] and not new[DAY][1] and not rows[0]["covered"]


def test_announcement_day_and_revisions_are_not_visible_early():
    data = _totals()
    late = data.tail(1).assign(operating_cash=900, published=DAY)
    revised = pd.concat([data, late], ignore_index=True)
    assert compare_scores(_scores(), revised, PARAMS) == compare_scores(_scores(), data, PARAMS)
    earlier = revised.copy()
    earlier.loc[earlier.index[-1], "published"] = DAY - pd.Timedelta(days=1)
    old, new, checks = compare_scores(_scores(), earlier, PARAMS)
    assert not old[DAY][1] and not new[DAY][1] and "版本日期" in checks[0]["reason"]
    scores = _scores()
    scores[DAY][1][0]["window_publications"][-1] = "2024-04-01"
    _, new, _ = compare_scores(scores, earlier, PARAMS)
    assert "score" in new[DAY][1][0]
    conflicting = pd.concat([earlier, earlier.tail(1).assign(net_profit=0)])
    with pytest.raises(ValueError, match="冲突"):
        compare_scores(_scores(), conflicting, PARAMS)
    old, new, _ = compare_scores(_scores(), pd.concat([data.iloc[:-1], late]), PARAMS)
    assert not old[DAY][1] and not new[DAY][1]


def test_loss_and_negative_latest_cash_do_not_qualify():
    data = _totals()
    data.loc[2, "net_profit"] = -1.
    old, new, checks = compare_scores(_scores(), data, PARAMS)
    assert old[DAY][1] and not new[DAY][1] and checks[0]["covered"]
    assert "合并净利润" in checks[0]["reason"]
    data = _totals()
    data.loc[2, "operating_cash"] = 500.
    data.loc[3, "operating_cash"] = -1.
    _, new, checks = compare_scores(_scores(), data, PARAMS)
    assert checks[0]["consolidated"] > .8 and "score" not in new[DAY][1][0]
