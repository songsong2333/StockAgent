"""可回溯的趋势分量；所有数据截在决策日之前。"""
from pathlib import Path
import numpy as np
import pandas as pd
from collector.nasdaq_collector import nasdaq_dir, asof_align

COMPONENTS = ('t_ma50', 't_ma250', 't_donchian', 't_er', 't_vix',
              't_news', 't_crowding', 't_a_rel')


def trend_state(cfg, asof, snapshot=None) -> dict:
    day = pd.Timestamp(asof).normalize()
    root = nasdaq_dir(cfg)

    def read(path, keys=None):
        if not path.exists():
            return pd.DataFrame()
        d = pd.read_parquet(path).copy()
        d['date'] = pd.to_datetime(d['date']).dt.normalize()
        return d[d.date < day].sort_values('date').drop_duplicates(keys or 'date', keep='last')

    def close(d):
        return pd.to_numeric(d.set_index('date')['close'], errors='coerce').dropna() if not d.empty else pd.Series(dtype=float)

    def at(s):
        return float(asof_align([day], s, lag=1).iloc[0])

    c = {k: None for k in COMPONENTS}
    nd = read(root / 'idx_NDX.parquet')
    s = close(nd)
    if len(s):
        for n in (50, 250):
            c[f't_ma{n}'] = at(np.tanh((s / s.rolling(n).mean() - 1) * 50))
        hi = s.rolling(20).max()
        lo = s.rolling(20).min()
        c['t_donchian'] = at(2 * (s - lo) / (hi - lo).replace(0, np.nan) - 1)
        delta = s.diff(30)
        er = delta.abs() / s.diff().abs().rolling(30).sum().replace(0, np.nan)
        c['t_er'] = at(np.sign(delta) * er)
    vx = close(read(root / 'idx_VX.parquet'))
    if len(vx):
        c['t_vix'] = at(1 - 2 * vx.rolling(60).apply(lambda x: (x <= x.iloc[-1]).mean()))
    nw = read(root / 'news_sentiment.parquet')
    if not nw.empty and 'score' in nw:
        c['t_news'] = at(nw.set_index('date')['score'])
    # 复用原因子的方向分；截断其全部输入，避免盘中/未来行进入合成。
    from strategy.nasdaq_factors import NasdaqCtx, f_crowding
    etfs = {p.stem[4:]: read(p) for p in root.glob('etf_*.parquet')}
    etfs = {k: v for k, v in etfs.items() if not v.empty}
    parts = [read(root / f, keys=['date', 'code']) for f in ('premium_hist.parquet', 'premium.parquet')]
    pm = pd.concat(parts, ignore_index=True)
    if not pm.empty:
        pm = pm.drop_duplicates(['date', 'code'], keep='last')
    dates = sorted({x for d in etfs.values() for x in d.date})
    if dates:
        ctx = NasdaqCtx(cfg=cfg, a_dates=pd.DatetimeIndex(dates), etf=etfs, premium=pm)
        crowding = f_crowding(ctx)
        if np.isfinite(at(crowding['raw_vol_ratio'])):
            c['t_crowding'] = -at(crowding['crowding'])
    index_root = Path(cfg.get('paths', {}).get('index_daily_dir', 'data/index_daily'))
    if not index_root.is_absolute():
        from common import PROJECT_ROOT
        index_root = PROJECT_ROOT / index_root
    a = close(read(index_root / 'sh000300.parquet'))
    if len(a) >= 21 and len(s) >= 21:
        # 各市场先计算自身20场收益，再按日历滞后对齐。
        c['t_a_rel'] = float(np.tanh((at(a.pct_change(20, fill_method=None)) - at(s.pct_change(20, fill_method=None))) * -10))
    c = {k: float(np.clip(v, -1, 1)) if v is not None and np.isfinite(v) else None for k, v in c.items()}
    vals = [v for v in c.values() if v is not None]
    return {'score': float(np.mean(vals)) if vals else 0.0, 'components': c,
            'n_components': len(vals), 'asof': str(day.date())}


def trend_series(cfg, dates) -> pd.Series:
    """一次读取输入，计算全部决策日的 score；按日历 lag=1 对齐。

    所有滚动量都是因果前缀函数；先在原市场日历算，再对齐到决策日。
    保留分量顺序及 np.mean 的标量归约方式，避免合成分数舍入漂移。
    """
    days = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if days.empty:
        return pd.Series(index=days, dtype=float, name='score')
    root = nasdaq_dir(cfg)

    def read(path, keys=None):
        if not path.exists():
            return pd.DataFrame()
        d = pd.read_parquet(path).copy()
        d['date'] = pd.to_datetime(d['date']).dt.normalize()
        return d[d.date < days.max()].sort_values('date').drop_duplicates(keys or 'date', keep='last')

    def close(d):
        return pd.to_numeric(d.set_index('date')['close'], errors='coerce').dropna() if not d.empty else pd.Series(dtype=float)

    def align(s):
        return asof_align(days.unique(), s, lag=1).reindex(days).to_numpy(float)

    components = {k: np.full(len(days), np.nan) for k in COMPONENTS}
    s = close(read(root / 'idx_NDX.parquet'))
    if len(s):
        for n in (50, 250):
            components[f't_ma{n}'] = align(np.tanh((s / s.rolling(n).mean() - 1) * 50))
        hi, lo = s.rolling(20).max(), s.rolling(20).min()
        components['t_donchian'] = align(2 * (s - lo) / (hi - lo).replace(0, np.nan) - 1)
        delta = s.diff(30)
        er = delta.abs() / s.diff().abs().rolling(30).sum().replace(0, np.nan)
        components['t_er'] = align(np.sign(delta) * er)
    vx = close(read(root / 'idx_VX.parquet'))
    if len(vx):
        components['t_vix'] = align(1 - 2 * vx.rolling(60).apply(lambda x: (x <= x.iloc[-1]).mean()))
    nw = read(root / 'news_sentiment.parquet')
    if not nw.empty and 'score' in nw:
        components['t_news'] = align(nw.set_index('date')['score'])
    from strategy.nasdaq_factors import NasdaqCtx, f_crowding
    etfs = {p.stem[4:]: read(p) for p in root.glob('etf_*.parquet')}
    etfs = {k: v for k, v in etfs.items() if not v.empty}
    parts = [read(root / f, keys=['date', 'code']) for f in ('premium_hist.parquet', 'premium.parquet')]
    pm = pd.concat(parts, ignore_index=True)
    if not pm.empty:
        pm = pm.drop_duplicates(['date', 'code'], keep='last')
    a_dates = sorted({x for d in etfs.values() for x in d.date})
    if a_dates:
        crowd = f_crowding(NasdaqCtx(cfg=cfg, a_dates=pd.DatetimeIndex(a_dates), etf=etfs, premium=pm))
        raw = align(crowd['raw_vol_ratio'])
        components['t_crowding'] = np.where(np.isfinite(raw), -align(crowd['crowding']), np.nan)
    index_root = Path(cfg.get('paths', {}).get('index_daily_dir', 'data/index_daily'))
    if not index_root.is_absolute():
        from common import PROJECT_ROOT
        index_root = PROJECT_ROOT / index_root
    a = close(read(index_root / 'sh000300.parquet'))
    if len(a) >= 21 and len(s) >= 21:
        components['t_a_rel'] = np.tanh((align(a.pct_change(20, fill_method=None)) - align(s.pct_change(20, fill_method=None))) * -10)
    matrix = np.clip(np.column_stack(list(components.values())), -1, 1)
    scores = [float(np.mean(row[np.isfinite(row)])) if np.isfinite(row).any() else 0.0 for row in matrix]
    return pd.Series(scores, index=days, name='score')
