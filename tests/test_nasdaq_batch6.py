"""批次6：新鲜度证据、分层决策、展示与额度隔离。"""
from copy import deepcopy
import json

import pandas as pd
import pytest
from collector import nasdaq_realtime as rt
from collector import nasdaq_collector as nc
from common import load_config
from live import nasdaq_positions as pos
from live.nasdaq_intraday_brief import process_run, render_text
from live.nasdaq_brief import build_brief
from strategy import nasdaq_intraday as ni, nasdaq_strategy as ns, nasdaq_factors as nf


@pytest.mark.parametrize('date,volume,clock,state', [
    ('2026-10-09', 100, '11:00', 'stale_quote_date'),
    ('2026-10-09', 0, '09:35', 'stale_quote_date'),
    ('2026-10-12', 0, '09:35', 'stale_no_trade'),
    ('2026-10-12', None, '11:00', 'stale_no_trade'),
    ('2026-10-12', 100, '10:29', 'stale_premarket'),
    ('2026-10-12', 100, '10:30', 'fresh'),
])
def test_freshness_priority_and_equal_close(date, volume, clock, state):
    result = rt.quote_freshness({'date': date, 'volume': volume, 'price': 2.636, 'prev_close': 2.636},
                                now='2026-10-12 '+clock)
    assert result['state'] == state
    assert result['evidence']['price_equals_prev_close'] is True
    assert result['reason']


def test_configured_window():
    assert load_config()['nasdaq']['intraday']['quote_fresh_after'] == '10:30'
    assert rt.quote_freshness({'quote_date':'2026-10-12', 'volume':100},
                             now='2026-10-12 10:45', fresh_after='11:00')['state'] == 'stale_premarket'


def test_realtime_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, '_realtime_path', lambda cfg: tmp_path/'realtime.parquet')
    frame = pd.DataFrame([dict(code='513110', price=2.636, prev_close=2.636, volume=89055683,
                               date='2026-10-12', time='15:34:58', quote_state='fresh')])
    rt._append_realtime({}, {'asof':'2026-10-12 15:35', 'etf':frame})
    saved = pd.read_parquet(tmp_path/'realtime.parquet')
    assert {'prev_close', 'volume', 'quote_date', 'quote_time'} <= set(saved.columns)
    assert saved.iloc[0][['prev_close','volume','quote_date','quote_time']].tolist() == [2.636,89055683,'2026-10-12','15:34:58']


@pytest.fixture
def setup_plan(tmp_path, monkeypatch):
    cfg = deepcopy(load_config()); cfg['paths']['nasdaq_dir'] = str(tmp_path)
    monkeypatch.setattr(pos, '_path', lambda c: tmp_path/'positions.json')
    pos.record_fill(cfg, code='513110', side='buy', shares=1000, price=1., filled_at='2026-10-09', trade_id='seed')
    monkeypatch.setattr(nf, 'latest_snapshot', lambda *a, **k: {'ok':True,'score_dca':0.,'score':0.})
    monkeypatch.setattr(ns, '_oversold_depth', lambda *a, **k: (0.,0.))
    monkeypatch.setattr(ns, 'trend_frame', lambda *a, **k: pd.DataFrame({'atr':[.02]}))
    monkeypatch.setattr(nc, 'load_etf_daily', lambda *a, **k: pd.DataFrame({'date':['2026-10-09'],'close':[2.]}))
    monkeypatch.setattr(pos, 'refresh_peak', lambda c, **kw: kw['st'])
    monkeypatch.setattr(ni, 'update_pause_streak', lambda *a: 0)
    rows = [dict(code=c, name=c, price=2., prev_close=2., fair=2./1.1, premium=.1,
                 premium_anchor=.1,premium_sigma=.02,premium_z=0.,premium_regime_n=60,
                 nav=1.8,nav_date='2026-10-09',date='2026-10-12',time='10:30:00',volume=100.)
            for c in ['513110','513100','159941']]
    fut = pd.DataFrame([{'sym':s,'price':30000.,'pct':.01} for s in ['NQ','ES','VX','CL','GC']])
    snap = {'asof':'2026-10-12 10:30','etf':pd.DataFrame(rows),'futures':fut,
            'lead':{'nq_lead':.01,'nq_lead_daily':.02},'trend':{'score':0.}}
    return cfg, snap


def test_all_stale_premarket_and_no_intents(setup_plan, monkeypatch):
    cfg, snap = setup_plan; snap['asof']='2026-10-12 09:35'
    monkeypatch.setattr(ns, 'select_etfs', lambda *a, **k: pytest.fail('盘前不得选池'))
    monkeypatch.setattr(ni, 'build_buys', lambda *a, **k: pytest.fail('盘前不得生成买入'))
    monkeypatch.setattr(ni, 'build_sells', lambda *a, **k: pytest.fail('盘前不得生成卖出'))
    before = pos._path(cfg).read_bytes()
    p = ni.plan(cfg, snap)
    assert p['mode']=='premarket' and p['buys']['orders']==[] and p['sells']['positions']==[]
    assert p['buys']['strategy_market_value_cny']==2000.
    assert 'strategy_market_value_unavailable' not in json.dumps(p, ensure_ascii=False)
    assert p['premarket']['futures'][0]['sym']=='NQ'
    assert p['premarket']['nq_lead']==.01 and p['premarket']['nq_lead_daily']==.02
    assert len(p['premarket']['reference_premiums'])==3
    text = render_text(p, brief_mode="full")
    assert '不据以决策' in text and 'T-1 收盘' in text and 'GC' in text
    process_run(cfg, p)
    assert pos._path(cfg).read_bytes() == before
    pos.register_issued_intents(cfg, p)
    assert pos._path(cfg).read_bytes()==before


def test_partial_stale_only_excludes_one(setup_plan, monkeypatch):
    cfg, snap = setup_plan
    snap['etf'].loc[0,'volume']=0
    seen=[]
    def select(c, frame, **kw):
        seen.extend(frame['code'])
        rows=frame.to_dict('records');return {'all':rows,'picks':rows,'gate':{}}
    monkeypatch.setattr(ns,'select_etfs',select)
    p=ni.plan(cfg,snap)
    assert p['mode']=='normal'
    assert set(seen)=={'513100','159941'}
    assert p['buys']['orders'] and p['buys']['orders'][0]['base_shares']>0
    assert all(o['code']!='513110' for o in p['buys']['orders'])
    assert p['sells']['positions']==[]  # stale 持仓不能回退日线生成卖出
    assert p['buys']['strategy_market_value_cny']==2000.


@pytest.fixture
def ledger():
    """初始负成本持仓 -50 元，之后新增买入流水 400 元。"""
    st = pos._empty()
    st['positions']['513100'] = dict(code='513100', shares=100, avg_cost=-0.5, peak=2.)
    pos._fill(st, code='513110', side='buy', shares=200, price=2.,
              trade_id='seed', filled_at='2026-10-09')
    return st


def test_book_cost_and_cost_independent_allowance(ledger):
    st = ledger
    shown = pos.investment_display(st)
    assert shown['book_cost_cny'] == 350.
    assert shown['book_cost_detail']['513100']['book_cost_cny'] == -50.
    assert shown['book_cost_detail']['513110']['book_cost_cny'] == 400.
    assert shown['net_invested_cny'] == 400.
    cfg=load_config();quotes=[{'code':c,'price':2.} for c in st['positions']]
    original=json.dumps(ns.buy_allowance(cfg, **pos.account_constraints(cfg,st,quotes)),sort_keys=True).encode()
    for cost in [-1e100,0.,1e100,-121.474]:
        for h in st['positions'].values(): h['avg_cost']=cost
        assert json.dumps(ns.buy_allowance(cfg, **pos.account_constraints(cfg,st,quotes)),sort_keys=True).encode()==original
    for name in ['buy_allowance','build_buys','dca_plan','account_constraints']:
        assert name in pos.investment_display.__doc__
    import inspect
    for fn in [ns.buy_allowance,ni.build_buys,ns.dca_plan,pos.account_constraints]:
        source=inspect.getsource(fn)
        assert 'book_cost_cny' not in source and 'net_invested_cny' not in source


@pytest.mark.parametrize('filled', [False, True])
def test_display_log_branches(tmp_path, monkeypatch, filled, ledger):
    cfg=deepcopy(load_config());st=ledger
    monkeypatch.setattr(pos,'_path',lambda c: tmp_path/'positions.json')
    cfg['paths']['nasdaq_dir']=str(tmp_path)
    if not filled:
        st['log']=[]
        st['reconciliation']['baseline']['log_index']=0
    pos._path(cfg).write_text(json.dumps(st))
    st = pos.load(cfg)
    display=pos.investment_display(st,85151.8)
    assert display['book_cost_cny'] == 350.
    p={'investment_display':display,'ledger_status':pos.ledger_status(cfg,st)}
    texts=[render_text(p, brief_mode="full"),build_brief(cfg,p, brief_mode="full")['text'],pos.show(cfg)]
    for text in texts:
        assert f"{display['book_cost_cny']:,.2f}" in text
        assert all(c in text for c in st['positions'])
        if filled:
            assert f"{display['net_invested_cny']:,.2f}" in text and st['last_trade_recorded_at'] in text
            assert '未知（无成交流水）' not in text
        else:
            assert '未知（无成交流水）' in text and '从未（无成交流水）' in text
            assert st['last_trade_recorded_at'] not in text


def test_snapshot_retains_stale_row_and_volume(monkeypatch):
    raw = dict(code='513110',name='ETF',price=2.636,prev_close=2.636,volume=0.,
               date='2026-10-12',time='09:35:00',bid=2.635,ask=2.637,amount=0.,pct=0.)
    monkeypatch.setattr(rt,'fetch_etf_realtime',lambda *a: pd.DataFrame([raw]))
    monkeypatch.setattr(rt,'fetch_futures_realtime',lambda *a: pd.DataFrame())
    monkeypatch.setattr(rt,'load_nav_basis',lambda *a,**k: {})
    monkeypatch.setattr(rt,'fair_value',lambda *a,**k: {'fair':2.4})
    monkeypatch.setattr(rt,'intraday_lead',lambda *a,**k: {})
    monkeypatch.setattr(nc,'pool_codes',lambda *a: ['513110'])
    monkeypatch.setattr(nc,'premium_regime',lambda *a,**k: {})
    monkeypatch.setattr(nc,'premium_percentile',lambda *a,**k: None)
    snap=rt.snapshot(load_config(),save=False)
    assert len(snap['etf'])==1
    row=snap['etf'].iloc[0]
    assert row['volume']==0 and row['prev_close']==2.636
    assert row['date']=='2026-10-12' and row['time']=='09:35:00'
    assert row['quote_state']!='fresh' and row['quote_stale_reason']


def test_missing_log_is_unknown_without_affecting_book(ledger):
    st=ledger;st.pop('log')
    shown=pos.investment_display(st)
    assert shown['net_invested_cny'] is None and shown['book_cost_cny'] == 350.
    assert pos.ledger_status(load_config(),st)['last_trade_recorded_at']=='从未（无成交流水）'


def test_declared_stale_never_becomes_decision(setup_plan,monkeypatch):
    cfg,snap=setup_plan
    snap['etf']['quote_state']='stale_no_trade'
    monkeypatch.setattr(ns,'select_etfs',lambda *a,**k: pytest.fail('stale 不得进选池'))
    p=ni.plan(cfg,snap)
    assert p['mode']=='premarket' and p['buys']['orders']==[]
    assert ni.build_buys(cfg,{'mode':'premarket'}, {}, {})['orders']==[]


def test_nq_display_only_even_with_legacy_nonzero_config(setup_plan,monkeypatch):
    cfg,snap=setup_plan
    cfg['nasdaq']['intraday'].update(nq_tilt_beta=.99,nq_tilt_cap=.5)
    rows=snap['etf'].to_dict('records');sel={'all':rows,'picks':rows}
    # 覆盖 factor score、倍率、价格和数量；配置旧值也不能重新启用该信号。
    baseline=None
    for nq in [None,-.99,0.,.99]:
        p=ni.build_buys(cfg,{**snap,'lead':{'nq_lead':nq,'nq_lead_daily':nq}},sel,
                        {'ok':True,'score_dca':.123,'score':.456})
        encoded=json.dumps(p,sort_keys=True,default=str).encode()
        if baseline is None: baseline=encoded
        assert encoded==baseline and p['nq_tilt']==0.


def test_premarket_unknown_valuation_is_not_zero(setup_plan,monkeypatch):
    cfg,snap=setup_plan;snap['asof']='2026-10-12 09:35'
    monkeypatch.setattr(nc,'load_etf_daily',lambda *a,**k: pd.DataFrame())
    p=ni.plan(cfg,snap)
    assert p['mode']=='premarket' and p['buys']['orders']==[]
    assert p['buys']['strategy_market_value_cny'] is None
    assert p['buys']['account_remaining_cny'] is None
    assert 'strategy_market_value_unavailable' not in json.dumps(p,ensure_ascii=False)
