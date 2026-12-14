# Stock Agent · A 股与 ETF 研究 Skill

Agent 通过 [`$stock-research`](skills/stock-research/SKILL.md) 研究 A 股价值股、红利 ETF 和场内 ETF 波段，检索研报与新闻，跟踪股价、RSI 和待验证假设。Skill 返回 JSON，调度和消息交付由调用 Agent 负责。Skill 不推送、不下单。

## 接入 Skill

在仓库根目录运行。Windows 构建使用 Python 3.11，macOS 运行 LightGBM 需要 `libomp`。

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows PowerShell 用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

保留仓库目录结构。仓库内的 `.agents/skills/stock-research` 和 `.claude/skills/stock-research` 均链接到 `skills/stock-research`。其他 Agent 可直接读取该目录的 `SKILL.md`，用脚本绝对路径从任意目录调用。首次运行用 `status` 查看本地状态，需要联网建库时再执行 `daily`。

```bash
python3 skills/stock-research/scripts/research.py status
python3 skills/stock-research/scripts/research.py search --code 000333 --kind report
python3 skills/stock-research/scripts/research.py prices --code 159941 --period 14
python3 skills/stock-research/scripts/research.py portfolio
python3 skills/stock-research/scripts/research.py daily
```

`daily` 联网索引研报、快讯、公告和收盘行情，复核到期假设，交易日收盘数据就绪时更新模拟组合。由调用 Agent 阅读原文、查找反证并以 `learn` 增补笔记。默认在 `data/knowledge/stock-research/` 保留 SQLite 研究库、每日归档和 `latest.md`。本地检索无需大模型密钥。`read` 会联网，读取研报首页需安装 Poppler。定时调用由本机 Codex 任务管理，其他机器克隆仓库后不会自动启动。

## 简报预览

默认使用本地缓存，两个盘中入口可加 `--live` 联网。先检查 `error`、`skipped`、`mode` 和数据时间，再使用 `text`。新检出不含行情、快照和个人账本。依赖持仓的简报需要已核实的本地账本，不能把未知持仓当成空仓。预览不会登记委托意图。

```bash
python3 skills/stock-research/scripts/research.py brief nasdaq-daily
python3 skills/stock-research/scripts/research.py brief nasdaq-intraday
python3 skills/stock-research/scripts/research.py brief nasdaq-review
python3 skills/stock-research/scripts/research.py brief etf-intraday
```

纳指简报的详略和标题由 `nasdaq.brief_mode` 与 `nasdaq.brief_title` 控制。直接运行 `scripts/run_nasdaq_*.py` 时结果打印到标准输出并在本地归档，加 `--dry-run` 仅预览。原有 A 股独立任务的通知配置不参与 Skill 调用。

## 长期价值与右侧波段

在「组合研究」查看固定主方案、滚动调权实验及前瞻记录。研究目标为扣费后年化 ≥ 10%、最大回撤幅度 ≤ 15%。模型只生成研究报告，不读取账户、不下单、不发送通知。

```bash
python scripts/run_portfolio.py --refresh             # 首次联网建立独立行情和年报缓存
python scripts/run_portfolio.py --refresh --audit     # 完整检验起投月、股票池、执行延迟和合并现金流
python scripts/run_portfolio.py --no-save             # 离线重算，不写入
python scripts/run_portfolio.py --as-of 2025-12-31    # 历史回放，单独存档
```

详见[组合研究与迭代](docs/组合研究.md)和[独立配置](config/portfolio.yaml)。原有 `run_daily.py` 仍运行个股模型。

## 按任务准备数据

主配置在 [config/config.yaml](config/config.yaml)。以下命令使用默认数据目录。历史采集会联网，已有日线从缓存末日向后更新，增大 `--years` 不会自动回填更早的数据。

### ETF 与周期探索

```bash
python scripts/init_etf.py --years 6                  # 全池，或加 --codes 510300,518880
python scripts/init_cycle.py --only hk,alt            # 补充港股和替代数据
python scripts/run_entry_exit.py                      # 采集指数数据并输出进出场信号
python scripts/run_entry_exit.py --no-collect         # 使用本地缓存
```

[ETF 标的池](config/etf_pool.yaml)分为宽基、行业和季节性三组。配置了 `index` 的标的优先用新浪指数日线，失败时回退到东财 ETF 行情。**指数点位不能当作 ETF 成交价**，核算盈亏前请确认数据来源。

周期探索可用 `python scripts/init_cycle.py --years 15` 一次采集全部类别。`--years` 只控制 ETF 和指数，港股与[替代数据](config/alt_sources.yaml)沿用 `collector.start_date`。

### 个股与 qlib

```bash
# 小样本验证采集，保留现有 qlib 数据集
python scripts/init_history.py --symbols 000001,600000 --years 3 --skip-dump

# 全市场采集和转换，耗时较长。已有完整原始数据时可改用 --skip-collect
python scripts/init_history.py --years 5
python scripts/run_backtest.py
python scripts/run_daily.py --dry-run
```

- `--symbols` 限制本次采集和转换范围。转换时会把所选股票和配置的基准写入 qlib 标的清单。用 `python scripts/init_history.py --skip-collect` 可从全部本地原始数据重建。
- 回测前检查 `universe` 指向的[自选股](config/watchlist.yaml)、`backtest.benchmark` 和 `model` 日期分段。数据应覆盖训练前六个月至测试结束，条数不足 `collector.exclude_new_days` 的标的会被过滤。
- 每日任务检查交易日，再采集、转换、生成操作单。`--dry-run` 禁止推送，仍会联网和写文件。启用推送需配置 `notify`、设置 `live.dry_run: false` 并去掉命令行的 `--dry-run`。

## 可选界面

用 `python -m streamlit run app/app.py` 启动浏览器界面。原生窗口用 `python app/desktop_app.py` 启动。打包、分发及用户目录见[构建应用](docs/构建应用.md)。

- **自研模型**集中管理自选股、数据采集、参数、回测、推荐持仓和模型训练。
- **ETF 策略**提供趋势择时、动量轮动、智能策略和周期探索。首次使用先采集对应数据。
- **研究助手**可选。使用对话功能需额外安装 `python -m pip install zhipuai` 并设置环境变量 `ZHIPUAI_API_KEY`，变量名由 `agent.api_key_env` 指定。

## 文件与维护

| 内容 | 默认位置 |
|---|---|
| 个股、基准及 qlib 数据集 | `data/raw/`、`data/qlib_data/` |
| ETF、港股、替代数据 | `data/etf/`、`data/hk/`、`data/store/` |
| 指数和纳指数据 | `data/index_min/`、`data/index_daily/`、`data/nasdaq/` |
| 回测报告和净值 | `data/cache/backtest_report.md`、`data/cache/backtest_netvalue.csv` |
| 目标持仓、调仓清单、操作单 | `data/cache/` 下的 `target_portfolio.csv`、`latest_signal.md`、`latest_order_sheet.md` |

**测试**可运行 `python -m pytest -q`。部分纳指用例依赖本地行情或快照，缺少数据时可能跳过。

**macOS 定时任务**使用 [launchd 模板](scheduler/com.stockagent.daily.plist)。先把模板内所有绝对路径改成实际项目路径，创建 `data/cache/logs/`，并核对通知配置。加载后每天 16:30 触发，脚本在非交易日跳过。

```bash
launchctl load scheduler/com.stockagent.daily.plist
tail -f data/cache/logs/daily.log
# 停用时执行 launchctl unload scheduler/com.stockagent.daily.plist
```
