"""批次4：底仓保底、L2 z资格、绝对/账户拒绝与真核验凭据。"""
from copy import deepcopy
import pytest
from common import load_config
from strategy import nasdaq_strategy as ns
from strategy.nasdaq_intraday import build_buys
from collector import nasdaq_collector as nc
from live import nasdaq_positions as ledger
from live.nasdaq_intraday_brief import render_text
from live.nasdaq_brief import build_brief

@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c=deepcopy(load_config());c['paths']['nasdaq_dir']=str(tmp_path)
    c['nasdaq']['dca'].update(z_gate_scope='l2',premium_factor_floor=.5)
    # 本文件全部断言按「日预算 4000 元」标定（600 股底仓、1200 元倍率预算等）。
    # 生产 daily_amount 在专项建仓期会变（2026-10-22 起 11200），不能拿来当测试前提
    # —— 否则一次调参就让这些用例测的不是「逻辑对不对」而是「配置恰好等于多少」(#18)。
    c['nasdaq']['dca']['daily_amount']=4000
    c['nasdaq']['intraday']['share_min']=600
    c['nasdaq']['intraday']['share_max']=3000
    monkeypatch.setattr(ns,'_oversold_depth',lambda *a,**k:(0.,0.))
    monkeypatch.setattr(nc,'premium_percentile',lambda *a,**k:None)
    return c

def row(z, premium=.1595, code='513110',price=1.80):
    a=premium-z*.0108
    return dict(code=code,name=code,price=price,fair=price/(1+premium),premium=premium,
                premium_z=z,premium_anchor=a,premium_sigma=.0108,premium_regime_n=60,
                premium_regime={'anchor':a,'sigma':.0108,'z':z,'n':60})

def plan(cfg, r, **kw):
    return build_buys(cfg, {'trend':{'score':0.}}, {'all':[r],'picks':[r]}, {'ok':True,'score_dca':0.}, **kw)

@pytest.mark.parametrize('z',[2.78,4.09,5.31])
def test_high_z_true_600_base_both_briefs(cfg,z):
    # 2026-10-09 最近收盘快照：159941 当前价 1.769 元。
    r=row(z,code='159941',price=1.769);b=plan(cfg,r);o=b['orders'][0]
    assert b['chosen']['code']=='159941'
    assert o['base_shares']==o['shares']==600 and o['add_shares']==o['tier2_shares']==0
    assert o['base_amount']==1061.4 and not o['floor_applied']
    assert b['mult']['premium_factor']==b['mult']['mult']==.5
    assert b['counts']['base_buyable']==1 and b['counts']['add_buyable']==0
    for text in [render_text({'buys':b}, brief_mode="full"),build_brief(cfg,{'buys':b,'dca':ns.dca_plan(cfg,{'score_dca':0.},{'all':[r],'picks':[r]})}, brief_mode="full")['text']]:
        assert '加仓已闸门' in text and '底仓仍按市价买 600 股' in text
        assert '熔断排除' not in text
        assert '底仓可买数 1 / 加仓可买数 0' in text
        assert '不是“今天不买”的闸门' in text


def test_negative_z_add_restored(cfg):
    b=plan(cfg,row(-.5));o=b['orders'][0]
    assert o['base_shares']==1600 and o['add_shares']==200
    assert b['mult']['premium_factor']==1.2 and o['lt2_allowed']
    assert b['counts']['base_buyable']==b['counts']['add_buyable']==1

@pytest.mark.parametrize('kw,reason',[({},'premium_over_cap'),({'strategy_market_value_cny':500000.},'strategy_cap_reached'),({'strategy_market_value_cny':None},'strategy_market_value_unavailable')])
def test_no_floor_revival(cfg,kw,reason):
    r=row(4.09,.2001 if not kw else .1595)
    b=plan(cfg,r,**kw);o=b['orders'][0]
    assert b['chosen'] is None
    assert o['shares']==o['base_shares']==o['add_shares']==0
    assert not o['floor_applied'] and b['budget_total']==0
    assert o['paused_reason']==reason

@pytest.mark.parametrize('delta,triggered',[(.0099,True),(.01,False),(.0101,False)])
def test_preference_new_base_set(cfg,delta,triggered):
    a=row(5.31,.10);p=row(4.09,.10+delta,'159941');p['held']=True
    d=ns.buy_selection(cfg,[p,a])
    assert d['baseline']['code']=='513110'
    assert d['triggered'] is triggered and len(d['buyable'])==2 and d['add_buyable']==[]
    p['premium']=.2001
    d=ns.buy_selection(cfg,[p,a])
    assert not d['triggered'] and d['selected']['code']=='513110'

@pytest.mark.parametrize('z,allowed',[(2.49999,True),(2.5,False),(2.78,False)])
def test_strict_l2_gate(cfg,z,allowed):
    d=ns.buy_selection(cfg,[row(z)])
    assert len(d['buyable'])==1 and bool(d['add_buyable']) is allowed


def test_floor_config_and_fallback(cfg):
    assert ns.premium_factor(.1595,anchor=.115,sigma=.0108)==.5
    cfg['nasdaq']['dca']['premium_factor_floor']=.7
    for rg in ({'anchor':.115,'sigma':.0108,'z':4.12},{}, {'anchor':.115,'sigma':0.}):
        m=ns.dca_multiplier(cfg,{'score_dca':0.},premium=.1595,regime=rg)
        assert m['premium_factor']==m['mult']==.7
    assert ns.premium_factor(None,floor_=.7)==.7


def test_verification_evidence_transitions(cfg):
    now='2026-10-11T12:00:00'
    st={'positions':{},'reconciliation':{}}
    assert ledger.ledger_status(cfg,st,now)['status']=='unavailable'
    st['last_trade_recorded_at']=now
    assert ledger.ledger_status(cfg,st,now)['status']=='recorded_unverified'
    assert '⚠️ 数量待核实' in ledger.status_text(ledger.ledger_status(cfg,st,now))
    st['reconciliation']={'verified_at':now,'verified_coverage_through':now}
    assert ledger.ledger_status(cfg,st,now)['status']=='verified'
    st['last_trade_recorded_at']='2026-10-16T12:00:00'
    assert ledger.ledger_status(cfg,st,'2026-10-16T12:00:00')['status']=='stale'
    st['reconciliation']['differences']=[{'shares':1}]
    assert ledger.ledger_status(cfg,st,now)['status']=='discrepancy'
    st['reconciliation']={'verified_at':now}
    status=ledger.ledger_status(cfg,st,now)
    assert status['status']=='recorded_unverified' and '数量待核实' in ledger.status_text(status)


def test_share_min_gap_replenishes_market_only(cfg):
    # 513110 最新收盘价 2.636：1200元倍率预算只够400股，缺口补至600。
    b=plan(cfg,row(5.31,price=2.636));o=b['orders'][0]
    assert o['shares']==o['base_shares']==600 and o['add_shares']==0
    assert o['floor_applied'] and o['amount']==1581.6


def test_brief_never_verified_with_unknown_coverage():
    text=ledger.status_text({'status':'verified','coverage_through':None})
    assert '账本状态: recorded_unverified' in text and '⚠️ 数量待核实' in text
