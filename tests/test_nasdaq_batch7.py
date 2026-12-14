"""批次7：本地简报、盘前护栏、连续缺报提示和全文一致性。"""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest
from common import load_config
from live import nasdaq_intraday_brief as brief
from live.nasdaq_brief import build_brief

GOLD = Path(__file__).parent / 'golden'

@pytest.fixture
def cfg(tmp_path):
    c = deepcopy(load_config())
    c['paths']['nasdaq_dir'] = str(tmp_path)
    return c

@pytest.fixture
def normal():
    return json.loads((GOLD / 'batch7_normal_input.json').read_text())

@pytest.fixture
def premarket():
    return json.loads((GOLD / 'batch7_premarket_input.json').read_text())


def _audit(cfg, day):
    path = Path(cfg["paths"]["nasdaq_dir"]) / "intraday" / f"{day:%Y-%m-%d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_premarket_alert_audit_archive_no_intents(cfg, premarket, monkeypatch, capsys):
    monkeypatch.setattr("live.nasdaq_positions.register_issued_intents",
                        lambda *a: pytest.fail("盘前不得登记意图"))
    start = datetime(2026, 10, 12, 9, 35)
    for i in range(1, 6):
        now = start + timedelta(minutes=30 * (i - 1))
        premarket["asof"] = str(now)
        brief.process_run(cfg, premarket, now=now)
        text = capsys.readouterr().out
        assert "等待新鲜 ETF 报价" in text and "未产生 ETF 买卖建议" in text
        assert ("持续未更新" in text) == (i >= 3)
        archive = brief.premarket_archive_path(cfg, premarket)
        assert brief.render_text(premarket) in archive.read_text(encoding="utf-8")
    audits = _audit(cfg, start)
    assert [r["premarket_runs"] for r in audits] == [1, 2, 3, 4, 5]
    assert all(r["premarket"] == premarket["premarket"] for r in audits)
    assert all("pushed" not in r and "fingerprint" not in r for r in audits)


def test_streak_reset_and_next_day(cfg, normal, premarket, capsys):
    day = datetime(2026, 10, 12, 10, 0)
    for plan in (premarket, premarket, normal, premarket, premarket, premarket):
        brief.process_run(cfg, plan, now=day)
    assert [r["premarket_runs"] for r in _audit(cfg, day)] == [1, 2, 0, 1, 2, 3]
    assert capsys.readouterr().out.count("持续未更新") == 1
    tomorrow = day + timedelta(days=1)
    premarket["asof"] = str(tomorrow)
    brief.process_run(cfg, premarket, now=tomorrow)
    assert _audit(cfg, tomorrow)[0]["premarket_runs"] == 1
    assert "持续未更新" not in capsys.readouterr().out


@pytest.mark.parametrize('channel',['intraday','daily'])
def test_advice_actions_and_removed_information(cfg, normal, channel):
    text=brief.render_text(normal,'advice') if channel=='intraday' else build_brief(cfg,normal)['text']
    for word in ['今日动作','卖出建议','成交后回填','规则化输出，非投资建议','市价成交','今日选中 513110','trend_score']:
        assert word in text
    for word in ['因子明细','全池溢价','期指','策略②','候选池（','ma50','nq_lead','峰值口径','quote_at']:
        assert word not in text


@pytest.mark.parametrize('channel',['intraday','daily'])
@pytest.mark.parametrize('alert',['ledger','data','pause','quota','collect'])
def test_advice_keeps_alerts(cfg,normal,channel,alert):
    if alert=='ledger': normal['ledger_status']={'status':'recorded_unverified'}; expected='数量待核实'
    elif alert=='data': normal['notes']=['数据失效：报价不可用']; expected='数据失效'
    elif alert=='pause': normal['buys'].update(paused_streak_days=5,pause_alert_days=5,paused_reason='绝对熔断'); expected='连续 5 个交易日'
    elif alert=='quota': normal['buys']['budget_overcommitted']=True; expected='额度异常'
    else: normal['notes']=['采集失败：行情源不可用']; expected='采集失败'
    text=brief.render_text(normal,'advice') if channel=='intraday' else build_brief(cfg,normal)['text']
    assert expected in text


@pytest.mark.parametrize('channel',['intraday','daily'])
@pytest.mark.parametrize('mode',['normal','premarket'])
def test_full_byte_identical_batch6(cfg,channel,mode):
    p=json.loads((GOLD/f'batch7_{mode}_input.json').read_text())
    cfg['nasdaq']['brief_mode']='full'
    text=brief.render_text(p,'full') if channel=='intraday' else build_brief(cfg,p)['text']
    assert text.encode()==(GOLD/f'batch6_{channel}_{mode}.txt').read_bytes()


@pytest.mark.parametrize("mode", ["normal", "premarket"])
def test_dry_run_no_files_or_state_changes(cfg, normal, premarket, mode, capsys):
    plan = normal if mode == "normal" else premarket
    brief.process_run(cfg, plan, dry_run=True)
    assert capsys.readouterr().out.strip() == brief.render_text(plan).strip()
    assert not list(Path(cfg["paths"]["nasdaq_dir"]).iterdir())


def test_archive_failure_only_warning(cfg, premarket, monkeypatch, capsys):
    def fail(*args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(brief, "premarket_archive_path", fail)
    brief.process_run(cfg, premarket)
    assert "等待新鲜 ETF 报价" in capsys.readouterr().out
    assert len(list((Path(cfg["paths"]["nasdaq_dir"]) / "intraday").glob("*.json"))) == 1


def test_default_mode_and_invalid_config():
    assert brief.configured_brief_mode({}) == "advice"
    assert load_config()["nasdaq"]["brief_mode"] == "advice"
    with pytest.raises(ValueError):
        brief.configured_brief_mode({"nasdaq": {"brief_mode": "bad"}})


@pytest.mark.parametrize('channel',['intraday','daily'])
def test_sell_tiers_hit_and_exclusive_group(cfg,normal,channel):
    normal['sells']={'positions':[{'code':'513110','name':'纳指ETF','shares':1000,'avg_cost':2.,'pnl_pct':.25,'sellable_shares':800,'reserved_shares':200,'tranches':[{'kind':'止盈1','target_price':2.5,'shares':400,'hit':True,'dist_pct':0.},{'kind':'移动止损','target_price':2.3,'shares':800,'dist_pct':-.08,'protective':True,'quantity_rule':'all_confirmed_remaining','reason':'保护余仓'}],'execution_protocol':{'description':'串行确认，累计不超过已确认持仓'}}]}
    text=brief.render_text(normal) if channel=='intraday' else build_brief(cfg,normal)['text']
    for value in ['卖出建议','止盈1','2.5','400','【已达】','移动止损','互斥退出组','串行确认','已确认可卖余仓']:
        assert value in text


def test_no_warning_truncation(normal):
    normal['notes']=[f'数据失效 notes {i}' for i in range(8)]
    normal['risks']=['动作风险1','动作风险2','动作风险3','额外资讯风险','额度超限告警','采集失败告警']
    text=brief.render_text(normal)
    assert all(n in text for n in normal['notes'])
    assert '额度超限告警' in text and '采集失败告警' in text
    assert '额外资讯风险' not in text


def test_account_compact_then_expand(normal):
    text=brief.account_section(normal,'advice')
    assert '\n' not in text and '额度' in text and '已用' in text
    normal['buys']['strategy_market_value_cny']=600000
    assert '额度异常' in brief.account_section(normal,'advice')


@pytest.mark.parametrize("mode", ["advice", "full"])
def test_local_output_uses_mode_config_and_is_never_suppressed(cfg, normal, mode, monkeypatch, capsys):
    monkeypatch.setattr("live.nasdaq_positions.register_issued_intents",
                        lambda *a: pytest.fail("本地渲染不得登记意图"))
    cfg["nasdaq"]["brief_mode"] = mode
    now = datetime(2026, 10, 12, 10, 35)
    for _ in range(2):
        brief.process_run(cfg, normal, now=now)
        assert capsys.readouterr().out.strip() == brief.render_text(normal, mode).strip()
    assert len(_audit(cfg, now)) == 2


@pytest.mark.parametrize("dry_run", [True, False])
def test_collection_failure_not_silent(cfg, dry_run, capsys):
    from scripts.run_nasdaq_intraday import collection_failure
    now = datetime(2026, 10, 12, 11)
    assert collection_failure(cfg, ["采集失败：源不可用"], now, dry_run) == 1
    assert "采集失败：源不可用" in capsys.readouterr().out
    if dry_run:
        assert not list(Path(cfg["paths"]["nasdaq_dir"]).iterdir())
    else:
        rec, = _audit(cfg, now)
        assert rec["mode"] == "collection_failed" and rec["code"] is None


def test_configurable_alert_threshold(cfg, premarket, capsys):
    cfg["nasdaq"]["intraday"]["premarket_alert_runs"] = 5
    start = datetime(2026, 10, 12, 9, 30)
    for i in range(1, 7):
        brief.process_run(cfg, premarket, now=start + timedelta(minutes=i))
        assert ("持续未更新" in capsys.readouterr().out) == (i >= 5)


@pytest.mark.parametrize('channel',['intraday','daily'])
def test_premarket_advice_still_keeps_pause_alert(cfg,premarket,channel):
    premarket['buys'].update(paused_streak_days=5,pause_alert_days=5,paused_reason='绝对熔断')
    text=brief.render_text(premarket) if channel=='intraday' else build_brief(cfg,premarket)['text']
    assert '连续 5 个交易日' in text and '绝对熔断' in text
    assert '盘前情报' not in text and '期指' not in text
