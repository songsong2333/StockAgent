"""只读复现九只最终池统计；计划成交为次交易日日线触价代理，不是券商成交。"""
import sys
import json
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import load_config
from collector import nasdaq_collector as nc
from strategy.nasdaq_strategy import select_etfs
from strategy.nasdaq_intraday import build_buys
from strategy.nasdaq_regime_batch import PremiumRegimeBatch
from strategy.nasdaq_trend_state import trend_series


def main():
    cfg=load_config();codes=nc.pool_codes(cfg)
    hist=pd.read_parquet(nc.nasdaq_dir(cfg)/'premium_hist.parquet')
    hist['date']=pd.to_datetime(hist['date'])
    hist=hist[hist.code.isin(codes)]
    wide=hist.pivot(index='date',columns='code',values='premium').reindex(columns=codes).dropna()
    recent=wide.tail(120)
    raw_delta=recent['159941']-recent.min(axis=1)
    raw_trigger=(raw_delta < .01) & ~((raw_delta-.01).abs()<1e-12)
    daily={c:nc.load_etf_daily(cfg,c).set_index('date') for c in codes}
    batch=PremiumRegimeBatch(cfg)
    regime={c:dict(zip(recent.index,batch.series(c,recent.index,premiums=recent[c].tolist()))) for c in codes}
    trend=dict(zip(recent.index,trend_series(cfg,recent.index).tolist()))
    def cached(cfg,code,premium=None,asof=None,**kw):
        return regime[code][pd.Timestamp(asof)]
    records=[]
    with patch.object(nc,'premium_regime',cached),patch.object(nc,'premium_percentile',lambda *a,**kw:None),patch('strategy.nasdaq_intraday.update_pause_streak',lambda *a:0):
        for day in recent.index:
            market=hist[hist.date==day].copy()
            holds=[{'code':'159941','shares':48000},{'code':'513100','shares':100}]
            mv=sum(h['shares']*float(market.set_index('code').loc[h['code'],'price']) for h in holds)
            sel=select_etfs(cfg,market,asof=str(day.date()),holdings=holds,strategy_market_value_cny=mv)
            for r in sel['all']:
                r['fair']=r['price']/(1+r['premium']) if r['price'] else None
            buys=build_buys(cfg,{'asof':str(day.date()),'trend':{'score':trend[day]}},sel,
                            {'asof':str(day.date()),'ok':True,'score_dca':0.},strategy_market_value_cny=mv)
            pref=buys['preference'];b=pref['baseline'];s=pref['selected']
            rec={'date':str(day.date()),'baseline':b['code'] if b else None,'selected':s['code'] if s else None,
                 'triggered':pref['triggered'],'delta':pref['preference_delta'],'extra_estimate':pref['expected_extra_amount'],
                 'reason':pref['reason'],'planned':0.,'fillable':0.,'has_next_session':False}
            if s and buys['orders']:
                order=buys['orders'][0];following=daily[s['code']][daily[s['code']].index>day]
                if len(following):
                    bar=following.iloc[0]
                    # 市价按次日开盘代理；额度风险未对未来开盘重新调整，仅审计触价。
                    rec.update(has_next_session=True,execution_date=str(pd.Timestamp(following.index[0]).date()),
                               planned=float(order['base_shares']*bar.open+order['add_amount']),
                               fillable=float(order['base_shares']*bar.open+(order['add_amount'] if bar.low<=order['target_price'] else 0)),
                               add_touched=bool(bar.low<=order['target_price']))
            records.append(rec)
    triggers=[r for r in records if r['triggered']]
    diverted=[r for r in triggers if r['selected']!=r['baseline']]
    planned=sum(r['planned'] for r in records);filled=sum(r['fillable'] for r in records)
    validations={}
    for c in codes:
        d=daily[c];h=hist[hist.code==c]
        validations[c]={'daily_rows':len(d),'premium_rows':len(h),'start':str(d.index.min().date()),'end':str(d.index.max().date()),
                        'duplicate_daily':int(d.index.duplicated().sum()),'invalid_close':int((~d.close.gt(0)|d.close.isna()).sum()),
                        'duplicate_premium':int(h.date.duplicated().sum()),'invalid_premium':int(h.premium.isna().sum())}
    out={'pool':codes,'data_validation':validations,'common_sample':{'n':len(wide),'start':str(wide.index.min().date()),'end':str(wide.index.max().date()),'minimum_winners':dict(Counter(wide.idxmin(axis=1)))},
         'recent120':{'n':len(recent),'start':str(recent.index.min().date()),'end':str(recent.index.max().date()),
                      'raw_baseline_winners':dict(Counter(recent.idxmin(axis=1))), 'raw_159941_within_1pp':int(raw_trigger.sum()),
                      'raw_extra_pp_all_days':float(raw_delta.where(raw_trigger,0).mean()*100),
                      'buyable_baseline_winners':dict(Counter(r['baseline'] for r in records)),
                      'triggered':len(triggers),'diverted':len(diverted),
                      'extra_pp_all_days':sum(r['delta'] for r in triggers)/len(records)*100,
                      'extra_pp_trigger_days':sum(r['delta'] for r in triggers)/len(triggers)*100 if triggers else 0,
                      'extra_pp_max':max([r['delta'] for r in triggers],default=0)*100},
         'fill_proxy':{'score_dca_assumption':0.,'holding_assumption':{'159941':48000,'513100':100},
                       'next_session_days':sum(r['has_next_session'] for r in records),'planned_cny':planned,'fillable_cny':filled,
                       'amount_completion':filled/planned if planned else None,'days_with_fill':sum(r['fillable']>0 for r in records)},
         'records':records}
    path=nc.nasdaq_dir(cfg)/'batch3_statistics.json';path.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ('records','data_validation')},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
