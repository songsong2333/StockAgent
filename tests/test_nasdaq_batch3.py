"""批次3：全池风险先行、唯一偏好与三种池的契约。"""
from copy import deepcopy
import pandas as pd
import pytest
import yaml
from common import load_config
from collector import nasdaq_collector as nc
from strategy import nasdaq_strategy as ns
from strategy.nasdaq_intraday import build_buys, build_sells, premium_frame, _enrich_selection
from live.nasdaq_intraday_brief import render_text
from live.nasdaq_brief import build_brief

@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = deepcopy(load_config())
    c['paths']['nasdaq_dir'] = str(tmp_path)
    monkeypatch.setattr(ns, '_oversold_depth', lambda *a, **kw: (0., 0.))
    monkeypatch.setattr(nc, 'premium_regime', lambda *a, **kw: {'anchor': .02, 'sigma': .01, 'z': 0., 'n': 60})
    monkeypatch.setattr(nc, 'premium_percentile', lambda *a, **kw: .5)
    return c

def rows(delta=.0099):
    return [dict(code='513870', name='基准', price=2., premium=.02, fair=2/1.02, premium_z=0.),
            dict(code='159941', name='广发', price=2., premium=.02+delta, fair=2/(1.02+delta), premium_z=0., held=True)]

@pytest.mark.parametrize('delta,triggered', [(.0099, True), (.01, False), (.0101, False)])
def test_strict_boundary(cfg, delta, triggered):
    d = ns.buy_selection(cfg, rows(delta), expected_amount=1020)
    assert d['triggered'] is triggered
    assert d['baseline']['code'] == '513870'
    assert d['selected']['code'] == ('159941' if triggered else '513870')
    assert d['preference_delta'] == pytest.approx(delta)
    assert d['expected_extra_amount'] == (9.9 if triggered else 0)
    assert d['reason'] == ('' if triggered else 'delta_ge_1pp')

@pytest.mark.parametrize('kind', ['hard', 'z'])
def test_blocked_baseline_and_display_limit(cfg, monkeypatch, kind):
    pool = nc.load_pool(cfg); pool['max_select'] = 1
    monkeypatch.setattr(nc, 'load_pool', lambda *a: pool)
    r = rows(.0099)
    bad = dict(code='513100', premium=-.01 if kind=='z' else .21, premium_z=3 if kind=='z' else 0, price=2., blocked=True)
    d = ns.buy_selection(cfg, [bad]+r)
    assert d['baseline']['code'] == ('513100' if kind=='z' else '513870')
    assert d['triggered'] is (kind=='hard')
    assert len(d['add_buyable']) == 2
    market = pd.DataFrame([dict(x, date='2026-10-09') for x in r])
    s = ns.select_etfs(cfg, market, holdings=[{'code':'159941','shares':100}], asof='2026-10-09')
    assert len(s['buyable']) == 2 and s['chosen']['code'] == '159941'
    assert len(s['picks']) == 1

@pytest.mark.parametrize('scenario,reason', [('no_holding','no_holding'), ('blocked','not_buyable'), ('no_price','not_buyable'), ('cap','strategy_cap_reached')])
def test_preference_constraints(cfg, scenario, reason):
    r=rows();kw={}
    if scenario=='no_holding': r[1]['held']=False
    if scenario=='blocked': r[1]['premium']=.21
    if scenario=='no_price': r[1]['price']=None
    if scenario=='cap': kw={'strategy_market_value_cny':500000}
    d=ns.buy_selection(cfg,r,**kw)
    assert not d['triggered'] and d['reason']==reason
    if scenario=='cap': assert not d['buyable'] and d['selected'] is None

@pytest.mark.parametrize('value',[0.,500000.])
def test_daily_intraday_identical_choice_and_audit(cfg,value):
    s=ns.select_etfs(cfg,pd.DataFrame([dict(x,date='2026-10-09') for x in rows()]),
                     asof='2026-10-09',holdings=[{'code':'159941','shares':100}])
    for r in s['all']: r['fair']=r['price']/(1+r['premium']) if r['price'] else None
    snap={'ok':True,'score_dca':0.,'asof':'2026-10-09'}
    d=ns.dca_plan(cfg,snap,s,strategy_market_value_cny=value)
    b=build_buys(cfg,{'asof':snap['asof'],'trend':{'score':0.}},s,snap,strategy_market_value_cny=value)
    assert d['chosen']==b['chosen']
    assert d['preference']==b['preference']
    assert d['preference']['triggered'] is (value==0.)

@pytest.mark.parametrize('n',[8,9])
def test_dynamic_pool_both_briefs(cfg,tmp_path,n):
    pool=nc.load_pool(cfg);pool['candidates']=pool['candidates'][:n]
    path=tmp_path/'pool.yaml';path.write_text(yaml.safe_dump(pool));cfg['nasdaq']['pool_file']=str(path)
    s=ns.select_etfs(cfg,pd.DataFrame([dict(x,date='2026-10-09') for x in rows()]),holdings=[])
    d=ns.dca_plan(cfg,{'score_dca':0.},s)
    b=build_buys(cfg,{},s,{'score_dca':0.})
    for text in (build_brief(cfg,{'selection':s,'dca':d,'buys':b}, brief_mode="full")['text'],render_text({'buys':b}, brief_mode="full")):
        assert f'池子大小 {n} / 数据有效数' in text
        assert '可买数' in text and '展示数' in text
        assert all(k in text for k in ['展示池','买入可选池','持仓管理池'])


def test_all_real_holdings_have_exit_even_without_quotes(cfg,monkeypatch):
    holds=[dict(code=c,shares=100,avg_cost=1.,peak=2.) for c in nc.pool_codes(cfg)]
    monkeypatch.setattr(ns,'trend_frame',lambda *a,**kw:pd.DataFrame())
    ns.select_etfs(cfg,pd.DataFrame(),holdings=holds)
    exits=build_sells(cfg,pd.DataFrame(),holds)
    assert len(holds)>nc.load_pool(cfg)['max_select']
    assert {h['code'] for h in exits['positions']} == {h['code'] for h in holds}
    text=render_text({'sells':exits}, brief_mode="full")
    assert all(h['code'] in text for h in holds)


def test_backfill_subset_never_overwrites(cfg,tmp_path):
    p=tmp_path/'premium_hist.parquet';p.write_bytes(b'preserve')
    with pytest.raises(ValueError,match='全部主池'):
        nc.backfill_premium(cfg,codes=['159660'],save=True)
    assert p.read_bytes()==b'preserve'


def test_insufficient_sample_explicit_fallback(cfg,monkeypatch):
    monkeypatch.setattr(nc,'premium_regime',lambda *a,**kw:None)
    market=pd.DataFrame([dict(x,date='2026-10-09') for x in rows(.02)])
    s=ns.select_etfs(cfg,market,holdings=[{'code':'159941','shares':100}])
    r=next(r for r in s['all'] if r['code']=='159941')
    assert r['premium_z'] is None and not r['blocked']
    assert r in s['buyable']
    assert ns.dca_multiplier(cfg, {'score_dca':0.}, premium=r['premium'])['premium_factor']==.5


def test_realtime_enrichment_preserves_unique_regime(cfg):
    market=pd.DataFrame([dict(x,date='2026-10-09',nav_date='2026-10-08') for x in rows()])
    s=ns.select_etfs(cfg,market,asof='2026-10-09',holdings=[{'code':'159941','shares':100}])
    rt=market.assign(premium_z=99.,premium_anchor=99.)
    _enrich_selection(s,rt)
    assert all(r['premium_z']==0. for r in s['all'] if r['premium'] is not None)
    assert set(premium_frame(rt,asof='2026-10-09')['date'])=={pd.Timestamp('2026-10-09')}


def test_lowest_z_blocked_second_buyable_baseline(cfg,monkeypatch):
    def regime(cfg, code, **kw):
        return {'anchor':.02,'sigma':.01,'z':3. if code=='513100' else 0.,'n':60}
    monkeypatch.setattr(nc,'premium_regime',regime)
    market=pd.DataFrame([dict(x,date='2026-10-09') for x in rows(.0099)+[dict(code='513100',name='blocked',price=2.,premium=.01)]])
    s=ns.select_etfs(cfg,market,holdings=[{'code':'159941','shares':100}],asof='2026-10-09')
    assert s['all'][0]['code']=='513100' and not s['all'][0]['blocked']
    assert not s['all'][0]['lt2_allowed']
    assert s['preference']['baseline']['code']=='513100'
    assert not s['preference']['triggered'] and s['chosen']['code']=='513100'


def test_strict_sub_boundary_no_tolerance_band(cfg):
    r=rows();r[1]['premium']=.029999999999
    assert ns.buy_selection(cfg,r)['triggered']


def test_no_preference_for_other_holdings(cfg):
    r=rows(.02);r[1]['held']=False
    r.append(dict(code='513100',price=2.,premium=.0201,premium_z=0.,held=True))
    d=ns.buy_selection(cfg,r)
    assert d['selected']['code']=='513870' and not d['triggered']
