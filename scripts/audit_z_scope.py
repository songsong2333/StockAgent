#!/usr/bin/env python
"""只读批次4成本审计；仅写审计 JSON，不改账本、行情、暂停状态或配置。

历史收盘快照的计划金额比较，并非成交回测。无持仓偏好、固定零市值隔离
z 作用域代价；另逐日验证额度用尽/市值未知。固定513110基准每天4000元。
"""
import sys
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config
from collector import nasdaq_collector as nc
from strategy import nasdaq_strategy as ns
from strategy.nasdaq_intraday import build_buys
from strategy.nasdaq_regime_batch import PremiumRegimeBatch
from strategy.nasdaq_trend_state import trend_series
from strategy.nasdaq_factors import build_factor_panel


def summarize(records, key):
    rows = [r[key] for r in records]
    amount = sum(r['amount'] for r in rows)
    return dict(days=len(rows), buy_days=sum(r['amount'] > 0 for r in rows),
                cumulative_cny=round(amount, 2), daily_mean_cny=round(amount/len(rows), 2),
                amount_weighted_premium=sum(r['amount']*r['premium'] for r in rows)/amount if amount else None)


def main():
    cfg = load_config()
    old = deepcopy(cfg); new = deepcopy(cfg)
    old['nasdaq']['dca'].update(z_gate_scope='all', premium_factor_floor=0.)
    old['nasdaq']['intraday']['share_min'] = 1000
    new['nasdaq']['dca'].update(z_gate_scope='l2', premium_factor_floor=.5)
    new['nasdaq']['intraday']['share_min'] = 600
    codes = nc.pool_codes(cfg)
    hist = pd.read_parquet(nc.nasdaq_dir(cfg)/'premium_hist.parquet')
    hist['date'] = pd.to_datetime(hist.date)
    hist = hist[hist.code.isin(codes) & (hist.date >= '2023-11-01')]
    wide = hist.pivot(index='date', columns='code', values='premium').reindex(columns=codes).dropna()
    prices = hist.pivot(index='date', columns='code', values='price').reindex(columns=codes)
    dates = wide.index.intersection(prices.dropna().index)
    dates = dates[(prices.loc[dates] > 0).all(axis=1)]
    wide = wide.loc[dates]
    batch = PremiumRegimeBatch(cfg)
    regimes = {c:dict(zip(dates, batch.series(c, dates, premiums=wide[c].tolist()))) for c in codes}
    trend = trend_series(cfg, dates)
    panel = build_factor_panel(cfg)
    score = panel['score_dca'].reindex(dates)
    # 原生产超跌函数逐日计算后缓存，仅减少重复读取；不复制其公式。
    ndx = nc.load_series(cfg, 'NDX')
    with patch.object(nc, 'load_series', lambda *a: ndx):
        oversold = {str(d.date()):ns._oversold_depth(cfg, asof=str(d.date())) for d in dates}
    records = []
    pool = nc.load_pool(cfg)
    with patch.object(nc, 'load_pool', lambda c: pool), patch.object(nc, 'premium_regime', lambda c, code, asof=None, **kw: regimes[code][pd.Timestamp(asof)]), patch.object(nc, 'premium_percentile', lambda *a: None), patch.object(ns, '_oversold_depth', lambda c, asof=None: oversold[asof]), patch('strategy.nasdaq_intraday.update_pause_streak', lambda *a:0):
        for day in dates:
            ds = str(day.date())
            rows = []
            for c in codes:
                rg = regimes[c][day]
                rows.append(dict(date=ds, code=c, name=c, price=float(prices.loc[day,c]), premium=float(wide.loc[day,c]),
                                 fair=float(prices.loc[day,c])/(1+float(wide.loc[day,c])),
                                 premium_regime=rg, premium_anchor=(rg or {}).get('anchor'), premium_sigma=(rg or {}).get('sigma'),
                                 premium_z=(rg or {}).get('z'), premium_regime_n=(rg or {}).get('n'), held=False))
            snap = {'asof':ds, 'trend':{'score':float(trend.loc[day])}}
            snapf = {'asof':ds, 'ok':bool(pd.notna(score.loc[day])), 'score_dca':float(score.loc[day]) if pd.notna(score.loc[day]) else None}
            def plan(conf, **kw):
                selected = ns.select_etfs(conf, pd.DataFrame(rows), asof=ds, holdings=[], **kw)
                for r in selected['all']:
                    r['fair'] = r['price']/(1+r['premium']) if r['price'] else None
                return build_buys(conf, snap, selected, snapf, **kw), selected['preference']
            rec = {'date':ds, 'all_z_veto':all(r['premium_z'] is not None and r['premium_z'] >= 2.5 for r in rows),
                   'all_absolute_halt':all(r['premium'] > .20 for r in rows)}
            for name, conf in [('current',old), ('new',new)]:
                buys, selection = plan(conf)
                o = buys['orders'][0] if buys['orders'] else {}
                rec[name] = dict(code=(selection['selected'] or {}).get('code'), shares=o.get('shares',0),
                                 base_shares=o.get('base_shares',0), add_shares=o.get('add_shares',0),
                                 amount=o.get('amount',0.), premium=o.get('premium',0.),
                                 absolute_min_code=selection['baseline']['code'] if selection['baseline'] else None)
            for label, value in [('cap_exhausted',500000.), ('market_value_unavailable',None)]:
                b, _ = plan(new, strategy_market_value_cny=value)
                rec[label+'_amount'] = sum(o['amount'] for o in b['orders'])
                assert rec[label+'_amount'] == 0
            if rec['all_absolute_halt']:
                assert rec['new']['amount'] == 0
            rec['fixed_513110'] = dict(amount=float(cfg['nasdaq']['dca']['daily_amount']), premium=float(wide.loc[day,'513110']))
            records.append(rec)
    def period(rs):
        result = {k:summarize(rs,k) for k in ('current','new','fixed_513110')}
        result.update(start=rs[0]['date'], end=rs[-1]['date'],
                      new_minus_current_cny=round(result['new']['cumulative_cny']-result['current']['cumulative_cny'],2),
                      new_minus_fixed_cny=round(result['new']['cumulative_cny']-result['fixed_513110']['cumulative_cny'],2),
                      new_minus_fixed_premium_pp=(result['new']['amount_weighted_premium']-result['fixed_513110']['amount_weighted_premium'])*100,
                      absolute_halt_days=sum(r['all_absolute_halt'] for r in rs),
                      cap_exhausted_days=0, market_value_unavailable_days=0,
                      absolute_halt_buy_cny=sum(r['new']['amount'] for r in rs if r['all_absolute_halt']),
                      cap_exhausted_scenario_days=len(rs), cap_exhausted_buy_cny=sum(r['cap_exhausted_amount'] for r in rs),
                      market_value_unavailable_scenario_days=len(rs), market_value_unavailable_buy_cny=sum(r['market_value_unavailable_amount'] for r in rs))
        return result
    out = dict(method='历史收盘价计划；真实因子面板、lag>=1趋势、生产regime/选择/数量/倍率。无持仓偏好，市值每日固定0，不滚动账户；额度场景独立逐日注入。加仓金额是计划，未断言成交。',
               full=period(records), recent120=period(records[-120:]),
               all_z_veto_new_buys=[r for r in records if r['all_z_veto']], records=records)
    path=nc.nasdaq_dir(cfg)/'batch4_cost_audit.json'
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({k:out[k] for k in ('method','full','recent120')},ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
