"""回测和信号生成共用的 qlib 数据集、Alpha158 因子与模型配置。"""
from __future__ import annotations

from typing import List, Union

import pandas as pd

from common import load_config, resolve_data_path, to_qlib_code


def load_universe(cfg: dict) -> Union[str, List[str]]:
    """读取股票池。返回 "all" 或 qlib 代码列表。"""
    uni = cfg.get("universe", "all")
    if uni == "all" or not uni:
        return "all"
    data = load_config(resolve_data_path(uni))
    stocks = data.get("stocks", []) if isinstance(data, dict) else data
    return [to_qlib_code(s["code"]) for s in stocks]


def build_handler_config(cfg: dict) -> dict:
    """回测和滚动推理采用相同的处理器，因子预热期均为六个月。"""
    m = cfg["model"]
    warmup = pd.Timestamp(m["train_start"]) - pd.DateOffset(months=6)
    label = m.get("label", "Ref($close, -2) / Ref($close, -1) - 1")
    return {
        "start_time": warmup.strftime("%Y-%m-%d"),
        "end_time": m["test_end"],
        "fit_start_time": m["train_start"],
        "fit_end_time": m["train_end"],
        "instruments": load_universe(cfg),   # watchlist 代码列表 或 "all"
        "infer_processors": [
            # 去极值 + 标准化
            {"class": "RobustZScoreNorm", "module_path": "qlib.data.dataset.processor",
             "kwargs": {"fields_group": "feature", "clip_outlier": True}},
            {"class": "Fillna", "module_path": "qlib.data.dataset.processor",
             "kwargs": {"fields_group": "feature"}},
        ],
        "learn_processors": [
            {"class": "DropnaLabel", "module_path": "qlib.data.dataset.processor"},
            # 截面排名归一化, 使 label 分布更稳
            {"class": "CSRankNorm", "module_path": "qlib.data.dataset.processor",
             "kwargs": {"fields_group": "label"}},
        ],
        "label": [label],
    }


def build_dataset_config(cfg: dict) -> dict:
    """构建 DatasetH 配置 (handler + 分段)。"""
    m = cfg["model"]
    return {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": build_handler_config(cfg),
            },
            "segments": {
                "train": (m["train_start"], m["train_end"]),
                "valid": (m["valid_start"], m["valid_end"]),
                "test": (m["test_start"], m["test_end"]),
            },
        },
    }


def build_live_dataset_config(cfg: dict, as_of) -> dict:
    """实盘推理数据集: 训练/验证窗滚动到 as_of 之前, test 段末端贴住 as_of。

    与回测的固定 test 段(build_dataset_config)解耦——回测要可复现, 实盘要反映最新数据。
    沿用 config 里训练/验证段的跨度长度, 整体右移使 test 末端 = as_of(最新可用交易日),
    这样模型预测的最新一天就是 as_of, 每日信号随数据更新而前移。

    as_of: 最新可用交易日(一般取 qlib 日历末日, 见 qlib_runner.latest_qlib_date)。
    """
    m = cfg["model"]
    fmt = lambda d: pd.Timestamp(d).strftime("%Y-%m-%d")
    as_of = pd.Timestamp(as_of)
    # 训练/验证跨度沿用 config, 保证与回测同口径的训练量
    train_len = pd.Timestamp(m["train_end"]) - pd.Timestamp(m["train_start"])
    valid_len = pd.Timestamp(m["valid_end"]) - pd.Timestamp(m["valid_start"])
    test_end = as_of
    test_start = test_end - pd.Timedelta(days=14)     # 近两周窗口, 取末日预测即可
    valid_end = test_start - pd.Timedelta(days=1)
    valid_start = valid_end - valid_len
    train_end = valid_start - pd.Timedelta(days=1)
    train_start = train_end - train_len
    shifted = {
        **m,
        "train_start": fmt(train_start), "train_end": fmt(train_end),
        "valid_start": fmt(valid_start), "valid_end": fmt(valid_end),
        "test_start": fmt(test_start), "test_end": fmt(test_end),
    }
    return build_dataset_config({**cfg, "model": shifted})


def build_model_config(cfg: dict) -> dict:
    """构建模型配置: lgbm / linear。"""
    cls = cfg["model"].get("model_class", "lgbm")
    if cls == "lgbm":
        return {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "num_leaves": 128,
                "learning_rate": 0.05,
                "n_estimators": 800,
                "colsample_bytree": 0.9,
                "subsample": 0.9,
                "lambda_l1": 0.5,
                "lambda_l2": 0.5,
            },
        }
    elif cls == "linear":
        return {
            "class": "LinearModel",
            "module_path": "qlib.contrib.model.linear",
            "kwargs": {"loss": "mse"},
        }
    raise ValueError(f"未知模型: {cls}")
