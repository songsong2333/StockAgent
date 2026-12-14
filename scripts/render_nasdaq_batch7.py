"""批次7真实快照离线渲染；不联网，不修改持仓。"""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_config
from scripts import run_nasdaq_intraday as runner
from strategy import nasdaq_intraday


def main():
    cfg = load_config()
    out = Path('reports/batch7')
    out.mkdir(parents=True, exist_ok=True)
    protected = [Path('data/nasdaq/positions.json')]
    hashes = lambda: {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in protected}
    before = hashes()
    inputs = {}
    original_plan = nasdaq_intraday.plan
    def capture_plan(*args, **kwargs):
        p = original_plan(*args, **kwargs)
        inputs[p['mode']] = p
        return p
    for mode in ('advice', 'full'):
        for label, snap, asof in (
            ('normal', 'reports/batch6/captured_realtime.parquet', '2026-10-12 21:29:54.492581'),
            ('premarket', 'data/nasdaq/realtime.parquet', '2026-10-12 09:35:09.824480'),
        ):
            import pandas as pd
            frame = pd.read_parquet(snap)
            times = pd.to_datetime(frame['ts'])
            if label == 'normal':
                ts = times.max()
            else:
                same = times[(times.dt.strftime('%Y-%m-%d %H:%M') == '2026-10-12 09:35')]
                if same.empty: raise RuntimeError('缺少真实 09:35 盘前快照')
                ts = same.iloc[0]
            local_cfg = deepcopy(cfg)
            local_cfg['nasdaq']['brief_mode'] = mode
            argv = ['run_nasdaq_intraday.py', '--dry-run', '--skip-collect', '--no-agent', '--snapshot-file', snap, '--asof', str(ts)]
            stream = io.StringIO()
            with patch.object(sys, 'argv', argv), patch.object(runner, 'load_config', return_value=local_cfg), patch.object(nasdaq_intraday, 'plan', side_effect=capture_plan), redirect_stdout(stream):
                assert runner.main() == 0
            (out / f'{mode}_{label}.txt').write_text(stream.getvalue(), encoding='utf-8')
    after = hashes()
    assert before == after, 'dry-run 修改了生产持仓'
    (out / 'dry_run_hashes.json').write_text(json.dumps({'before':before,'after':after,'unchanged':before==after},ensure_ascii=False,indent=2))
    for mode,p in inputs.items():
        (out / f'{mode}_plan.json').write_text(json.dumps(p,ensure_ascii=False,indent=2,default=str))
    print('四份真实产物已生成；生产持仓 MD5 不变')


if __name__ == '__main__':
    main()
