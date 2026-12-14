"""批次5：展示字段、峰值解释与双入口逐位证据。"""
from copy import deepcopy
import json
import re
import struct

import pandas as pd
import pytest

from common import load_config
from collector import nasdaq_collector as nc
from live import nasdaq_positions as ledger
from live.nasdaq_brief import build_brief
from live.nasdaq_intraday_brief import render_text
from strategy import nasdaq_strategy as ns
from strategy import nasdaq_intraday as ni


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = deepcopy(load_config())
    c['paths']['nasdaq_dir'] = str(tmp_path)
    monkeypatch.setattr(ns, '_oversold_depth', lambda *a, **k: (.123456, .076543))
    monkeypatch.setattr(nc, 'premium_percentile', lambda *a, **k: None)
    return c


def row(z=4.09, price=2.636, code='513110'):
    premium = .1595
    anchor = premium - z * .0108
    return dict(code=code, name=code, price=price, fair=price/(1+premium),
                premium=premium, premium_anchor=anchor, premium_sigma=.0108,
                premium_z=z, premium_regime_n=60,
                premium_regime=dict(anchor=anchor, sigma=.0108, z=z, n=60))


def seeded(cfg):
    ledger.record_fill(cfg, code='513110', side='buy', shares=1000, price=1.,
                       filled_at='2026-10-01', trade_id='seed')
    return ledger.load(cfg)


def daily(monkeypatch):
    monkeypatch.setattr(nc, 'load_etf_daily', lambda *a, **k: pd.DataFrame(
        {'date': ['2026-09-30', '2026-10-01', '2026-10-02', '2026-10-12'],
         'close': [9., 1.5, 1.769, 10.]}))


def test_peak_semantics_and_brief(cfg, monkeypatch):
    daily(monkeypatch)
    st = ledger.refresh_peak(cfg, seeded(cfg), asof='2026-10-11', save_it=False)
    assert st['positions']['513110']['peak'] == 1.769
    st = ledger.refresh_peak(cfg, st, asof='2026-10-11', live={'513110': 1.8}, save_it=False)
    assert st['positions']['513110']['peak'] == 1.8
    meaning = '建仓以来最高收盘价（盘中调用时含实时新高）'
    assert meaning in ledger.refresh_peak.__doc__
    assert meaning in build_brief(cfg, {}, brief_mode="full")['text']
    assert meaning in render_text({}, brief_mode="full")


@pytest.mark.parametrize('opened', [None, 'bad-date', 'NaT'])
def test_peak_unknown_opened_explicit_fallback(cfg, monkeypatch, opened):
    daily(monkeypatch)
    st = seeded(cfg)
    st['positions']['513110']['peak'] = 1.6
    if opened is None:
        st['positions']['513110'].pop('opened')
    else:
        st['positions']['513110']['opened'] = opened
    assert ledger.refresh_peak(cfg, st, asof='2026-10-11', save_it=False)['positions']['513110']['peak'] == 1.6
    assert ledger.refresh_peak(cfg, st, asof='2026-10-11', live={'513110': 1.7}, save_it=False)['positions']['513110']['peak'] == 1.7


def test_peak_write_does_not_refresh_verification(cfg, monkeypatch):
    daily(monkeypatch)
    st = seeded(cfg)
    st['reconciliation'].update(verified_at='2026-10-10T12:00:00',
                                verified_coverage_through='2026-10-10T11:00:00')
    ledger.save(cfg, st)
    before = ledger.ledger_status(cfg, st, now='2026-10-11T12:00:00')
    rec = deepcopy(st['reconciliation'])
    monkeypatch.setattr(ledger, '_now', lambda: '2026-10-11T13:00:00')
    ledger.refresh_peak(cfg, st, asof='2026-10-11')
    persisted = ledger.load(cfg)
    after = ledger.ledger_status(cfg, persisted, now='2026-10-11T12:00:00')
    assert after['written_at'] == after['peak_refreshed_at'] == '2026-10-11T13:00:00'
    assert before['written_at'] != after['written_at']
    assert persisted['reconciliation'] == rec
    assert (before['status'], before['freshness_hours']) == (after['status'], after['freshness_hours']) == ('verified', 24)


def test_daily_and_intraday_peak_call_contract(cfg, monkeypatch):
    from strategy import nasdaq_factors as nf
    from strategy import nasdaq_trend_state as nt
    st = seeded(cfg)
    r = row()
    r.update(date='2026-10-09', volume=100., time='10:30:00', nav_date='2026-10-08', nav_stale_days=0)
    frame = pd.DataFrame([r])
    sel = {'all':[r], 'picks':[r], 'gate':{}}
    monkeypatch.setattr(nc, 'load_premium', lambda *a, **k: frame)
    monkeypatch.setattr(ns, 'select_etfs', lambda *a, **k: deepcopy(sel))
    monkeypatch.setattr(ns, 'trend_signal', lambda *a, **k: {})
    monkeypatch.setattr(nt, 'trend_state', lambda *a, **k: {'score':0.})
    monkeypatch.setattr(ni, 'build_sells', lambda *a, **k: {})
    monkeypatch.setattr(nf, 'latest_snapshot', lambda *a, **k: {'ok':True,'score_dca':0.})
    calls = []
    def refresh(c, **kw):
        calls.append(kw)
        return kw['st']
    monkeypatch.setattr(ledger, 'refresh_peak', refresh)
    a = ns.run(cfg, snapshot={'ok':True, 'score_dca':0., 'asof':'2026-10-09'})
    b = ni.plan(cfg, snap={'asof':'2026-10-09 10:30:00', 'etf':frame, 'trend':{'score':0.}})
    assert len(calls) == 2
    assert calls[0]['asof'] == calls[1]['asof'] == '2026-10-09'
    assert 'live' not in calls[0] and calls[1]['live'] == {'513110':2.636}
    assert calls[0]['st']['positions'] == calls[1]['st']['positions'] == st['positions']
    assert a['investment_display'] == b['investment_display'] == {'net_invested_cny':1000., 'market_value_cny':2636., 'book_cost_cny':1000., 'book_cost_detail':{'513110':{'shares':1000,'avg_cost':1.,'book_cost_cny':1000.}}}


def test_allowance_bitwise_independent_of_any_cost(cfg):
    st = seeded(cfg)
    quotes = [{'code':'513110', 'price':2.636}]
    baseline = None
    for cost in [1., -121.122, -1e100, 1e100, 0.]:
        st['positions']['513110']['avg_cost'] = cost
        constraints = ledger.account_constraints(cfg, st, quotes)
        result = ns.buy_allowance(cfg, **constraints)
        encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
        if baseline is None:
            baseline = encoded
        assert encoded == baseline
        assert struct.pack('!d', result['strategy_market_value_cny']) == struct.pack('!d', 2636.)


def test_net_invested_cashflow_separate_display(cfg):
    st = seeded(cfg)
    ledger.record_fill(cfg, code='513110', side='sell', shares=100, price=2., fee=3., trade_id='sale')
    st = ledger.load(cfg)
    shown = ledger.investment_display(st, 2372.4)
    assert shown == {'net_invested_cny':800., 'market_value_cny':2372.4, 'book_cost_cny':900., 'book_cost_detail':{'513110':{'shares':900,'avg_cost':1.,'book_cost_cny':900.}}}
    for text in [build_brief(cfg, {'investment_display':shown}, brief_mode="full")['text'], render_text({'investment_display':shown}, brief_mode="full")]:
        assert '累计净投入（已录入流水，不含核验基线前的持仓）: 800.00 元' in text
        assert '策略市值（敞口）: 2372.4 元' in text
    assert '累计净投入（已录入流水，不含核验基线前的持仓）: 800.00 元' in ledger.show(cfg)


def test_negative_net_invested_never_releases_allowance(cfg):
    seeded(cfg)
    ledger.record_fill(cfg, code='513110', side='sell', shares=100, price=20., trade_id='repaid')
    st = ledger.load(cfg)
    st['positions']['513110']['avg_cost'] = -121.122
    constraints = ledger.account_constraints(cfg, st, [{'code':'513110', 'price':2.636}])
    assert ledger.investment_display(st, constraints['strategy_market_value_cny']) == {'net_invested_cny':-1000., 'market_value_cny':2372.4, 'book_cost_cny':-109009.8, 'book_cost_detail':{'513110':{'shares':900,'avg_cost':-121.122,'book_cost_cny':-109009.8}}}
    result = ns.buy_allowance(cfg, **constraints, strategy_cap_cny=2372.4)
    assert result['account_remaining_cny'] == 0 and result['account_reason'] == 'strategy_cap_reached'
    b = ni.build_buys(cfg, {}, {'all':[row()], 'picks':[row()]}, {'ok':True,'score_dca':0.}, **constraints, strategy_cap_cny=2372.4)
    assert b['orders'][0]['base_shares'] == 0 and not b['orders'][0]['floor_applied']


def test_same_source_bitwise_multiplier_and_selected_code(cfg):
    rows = [row(4.09), row(5.31, price=1.769, code='159941')]
    # 相同绝对溢价时保留输入顺序；同时验证大 NQ 波动不影响决策。
    sel = {'all':rows, 'picks':rows}
    factors = {'ok':True, 'score_dca':-.123456}
    d = ns.dca_plan(cfg, factors, sel)
    b = ni.build_buys(cfg, {'trend':{'score':.8}, 'lead':{'nq_lead':.99}}, sel, factors)
    dc = d['chosen']['code']; bc = b['chosen']['code']
    dm = d['per_etf'][dc]['mult']; bm = b['mult']['mult']
    print(f'dca_plan mult={dm!r}, code={dc}; build_buys mult={bm!r}, code={bc}; bytes={struct.pack("!d", dm).hex()}')
    assert struct.pack('!d', dm) == struct.pack('!d', bm)
    assert dc.encode() == bc.encode() == b'513110'
    ic = cfg['nasdaq']['intraday']
    assert abs(b['nq_tilt']) <= ic['nq_tilt_cap']
    assert 0 <= b['gap_cap_eff'] <= ic['gap_cap']
    neutral = ni.build_buys(cfg, {'trend':{'score':0.}}, sel, factors)
    assert neutral['mult'] == b['mult'] and neutral['chosen'] == b['chosen']


@pytest.mark.parametrize('z', [4.09, -1.])
def test_render_amounts_are_verifiable_both_entries(cfg, z):
    r = row(z)
    sel = {'all':[r], 'picks':[r]}
    factors = {'ok':True, 'score_dca':-.123456}
    d = ns.dca_plan(cfg, factors, sel)
    b = ni.build_buys(cfg, {}, sel, factors)
    head = b['orders'][0]
    texts = [build_brief(cfg, {'dca':d, 'buys':b}, brief_mode="full")['text'], render_text({'buys':b}, brief_mode="full")]
    for text in texts:
        assert '今日投入' not in text
        assert '底仓计划金额' in text and '加仓预算' in text
        amount = float(re.search(r'底仓计划金额 ¥([\d.]+)', text)[1])
        price, shares, execution = re.search(r'(\d+\.\d{4}) × ([\d,]+) 股 ≈ ¥([\d.]+)', text).groups()
        assert amount == float(execution) == head['base_amount']
        assert round(float(price) * int(shares.replace(',', '')), 2) == amount
        budget, state, add = re.search(r'加仓预算 ¥([\d.]+)（本次(已启用|未启用)）；可执行金额 ¥([\d.]+)', text).groups()
        assert float(budget) == head['add_budget_cny']
        assert float(add) == head['add_amount'] == round(head['add_shares'] * head['target_price'], 2)
        assert state == ('已启用' if head['add_shares'] else '未启用')
    assert re.search(r'底仓计划金额 ¥([\d.]+)', texts[0])[1] == re.search(r'底仓计划金额 ¥([\d.]+)', texts[1])[1]
    print('\nDAILY\n' + texts[0] + '\nINTRADAY\n' + texts[1])
