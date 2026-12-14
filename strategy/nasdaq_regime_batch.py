"""离线审计的 regime 输入快照：复用 premium_regime 本体，不复制公式。"""
from types import FunctionType

import pandas as pd
from collector.nasdaq_collector import load_premium, premium_regime, PREMIUM_REGIME_WINDOW_DEFAULT


class PremiumRegimeBatch:
    """读取一次历史，以独立 globals 注入内存 loader，不修改 collector 或全局状态。

    原函数仍执行清洗、窗口、median/std、z 与舍入；预切窗口仅减少其工作量。
    无 monkeypatch、无持久缓存；每次审计使用自己的不可变输入快照。
    """
    def __init__(self, cfg):
        self.cfg = cfg
        hist = load_premium(cfg, days=0).copy()
        self.histories = {}
        if not hist.empty and 'premium' in hist:
            hist['date'] = pd.to_datetime(hist['date'], errors='coerce')
            hist['premium'] = pd.to_numeric(hist['premium'], errors='coerce')
            hist = hist.dropna(subset=['date', 'premium'])
            for code, d in hist.groupby('code', sort=False):
                self.histories[str(code)] = d.sort_values('date').drop_duplicates('date', keep='last')
        namespace = dict(premium_regime.__globals__, load_premium=self._load)
        self.calculate = FunctionType(premium_regime.__code__, namespace,
                                      premium_regime.__name__, premium_regime.__defaults__,
                                      premium_regime.__closure__)
        self.calculate.__kwdefaults__ = premium_regime.__kwdefaults__
        self._window = pd.DataFrame()

    def _load(self, cfg, code=None, days=0):
        return self._window

    def series(self, code, dates, premiums=None, window=None):
        """每个日期仍调用同一个 premium_regime；循环内无文件 I/O。"""
        w = int(window or PREMIUM_REGIME_WINDOW_DEFAULT)
        hist = self.histories.get(str(code).zfill(6), pd.DataFrame())
        days = pd.DatetimeIndex(pd.to_datetime(dates))
        ends = hist.date.searchsorted(days, side='left') if not hist.empty else [0] * len(days)
        result = []
        for i, (day, end) in enumerate(zip(days, ends)):
            self._window = hist.iloc[max(0, end-w):end]
            result.append(self.calculate(self.cfg, code, window=w,
                                        premium=None if premiums is None else premiums[i], asof=day))
        return result
