"""隔离组合决策测试，避免使用开发者的持仓和实时行情。"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def nasdaq_sample(cfg, tmp_path):
    from live.nasdaq_positions import buy

    sample = deepcopy(cfg)
    root = tmp_path / "nasdaq"
    root.mkdir()
    sample["paths"].update(nasdaq_dir=str(root), index_daily_dir=str(tmp_path / "index"))
    dates = pd.bdate_range(end="2026-10-08", periods=520)
    rng = np.random.default_rng(73)
    close = 2 * np.exp(rng.normal(0, .008, len(dates)).cumsum())
    bars = pd.DataFrame({"date": dates, "open": close, "high": close * 1.01,
                         "low": close * .99, "close": close, "amount": 1e6, "volume": 5e5})
    for series in ("idx_NDX", "idx_IXIC", "etf_513100", "etf_513110"):
        bars.to_parquet(root / f"{series}.parquet", index=False)
    pd.concat([pd.DataFrame({"date": dates, "code": code, "price": close,
                             "premium": rng.normal(.09, .02, len(dates))})
               for code in ("513100", "513110")]).to_parquet(root / "premium.parquet", index=False)
    buy(sample, "513100", 1000, 2., date="2026-09-30")
    sample["_preview"] = True
    return sample
