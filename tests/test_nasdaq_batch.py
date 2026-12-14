"""离线批量接口的逐位回归及 I/O 边界。"""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def batch_cfg(tmp_path):
    root = tmp_path/'nasdaq'; root.mkdir()
    idx = tmp_path/'index'; idx.mkdir()
    cfg = {'paths': {'nasdaq_dir': str(root), 'index_daily_dir': str(idx)},
           'nasdaq': {'intraday': {'gap_cap': .015, 'target_q': -.5},
                      'dca': {'daily_amount': 4000}}}
    rng = np.random.default_rng(73)
    dates = pd.bdate_range('2024-01-01', periods=330)
    for name in ['idx_NDX', 'idx_VX', 'etf_513100', 'etf_159941']:
        d = pd.DataFrame({'date': dates, 'close': 100*np.exp(rng.normal(.001,.01,len(dates)).cumsum()),
                          'amount': rng.uniform(100,10000,len(dates))})
        d.to_parquet(root/f'{name}.parquet', index=False)
    d.to_parquet(idx/'sh000300.parquet', index=False)
    pd.DataFrame({'date': dates[::3], 'score': rng.uniform(-1,1,len(dates[::3]))}).to_parquet(root/'news_sentiment.parquet')
    pm = pd.DataFrame({'date': dates, 'code': '513100', 'premium': rng.normal(.08,.02,len(dates))})
    pm.to_parquet(root/'premium_hist.parquet', index=False)
    # 快照覆盖同日历史，最新数据不进入早期决策。
    pm.tail(5).assign(premium=.11).to_parquet(root/'premium.parquet', index=False)
    return cfg, dates


def test_trend_series_exact_scalar_random_dates(batch_cfg):
    from strategy.nasdaq_trend_state import trend_series, trend_state
    cfg, dates = batch_cfg
    chosen = dates[np.random.default_rng(42).choice(len(dates),30,replace=False)]
    batched = trend_series(cfg, chosen)
    for day in chosen:
        expected = trend_state(cfg,day)['score']
        assert trend_series(cfg,[day])[day] == expected
        assert batched[day] == expected
    print('trend_series == trend_state: 30 random dates, singleton + batch, exact equality PASS')


def test_regime_batch_exact_and_no_io(batch_cfg, monkeypatch):
    from collector.nasdaq_collector import premium_regime
    from strategy.nasdaq_regime_batch import PremiumRegimeBatch
    cfg, dates = batch_cfg
    chosen = dates[[0,19,20,59,60,120,250,327,329]]
    premiums = np.linspace(.04,.15,len(chosen))
    expected = {w: [premium_regime(cfg,'513100',asof=day,window=w,premium=p) for day,p in zip(chosen,premiums)] for w in (60,120)}
    batch = PremiumRegimeBatch(cfg)
    def forbidden(*a, **kw):
        raise AssertionError('batch date loop must not read parquet')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    for w in (60,120):
        assert batch.series('513100',chosen,premiums,window=w) == expected[w]


def test_combination_loop_no_io(batch_cfg, monkeypatch):
    from scripts.audit_premium_entry import prepare_regimes, combination_backtest
    from strategy.nasdaq_trend_state import trend_series
    cfg, dates = batch_cfg
    d = pd.DataFrame({'date': dates, 'premium': .08, 'fair': 2., 'close': 2.16, 'low': 2.1})
    d.attrs['code'] = '513100'
    batch = prepare_regimes(d,cfg)
    d.attrs['decision_regimes'] = dict(zip(d.date,batch.series('513100',d.date,[None]+d.premium.iloc[:-1].tolist())))
    d.attrs['trends'] = trend_series(cfg,d.date).to_numpy()
    monkeypatch.setattr(pd,'read_parquet',lambda *a, **kw: pytest.fail('execution loop reads parquet'))
    assert combination_backtest(d,cfg)['full']['n'] > 0


def test_audit_partial_json_survives_error(tmp_path, monkeypatch, batch_cfg):
    import json
    import scripts.audit_premium_entry as audit
    cfg, dates = batch_cfg
    d = pd.DataFrame({'date': dates, 'premium': .08, 'fair': 2., 'price': 2.16, 'close': 2.16, 'low': 2.1, 'high': 2.2})
    d.attrs['code'] = '513100'
    monkeypatch.setattr('common.load_config',lambda: cfg)
    monkeypatch.setattr(audit,'build_frame',lambda code: d)
    def combo(frame, config):
        if calls:
            raise RuntimeError('injected failure on second code')
        calls.append(1)
        return {}
    calls = []
    monkeypatch.setattr(audit,'combination_backtest',combo)
    output = tmp_path/'audit.json'
    with pytest.raises(RuntimeError, match='injected failure'):
        audit.run(['513100','159941'],5,str(output))
    assert json.loads(output.read_text())['513100']['ok']



def test_audit_empty_frame_writes_json(tmp_path, monkeypatch):
    import json
    import scripts.audit_premium_entry as audit
    monkeypatch.setattr('common.load_config',lambda: {'paths': {'nasdaq_dir': str(tmp_path)}})
    monkeypatch.setattr(audit,'build_frame',lambda code: pd.DataFrame())
    output = tmp_path/'audit.json'
    audit.run(['513100'],5,str(output))
    assert json.loads(output.read_text())['513100'] == {'ok': False, 'reason': '数据不足'}
