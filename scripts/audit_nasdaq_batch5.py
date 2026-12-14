"""只读 2026-10-09 真实归档输入，重算双入口并保存批次5渲染证据。"""
import json
import struct
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config
from live.nasdaq_brief import build_brief
from live.nasdaq_intraday_brief import render_text
from strategy import nasdaq_strategy as ns
from strategy import nasdaq_intraday as ni


def main():
    cfg = load_config()
    folder = Path(cfg['paths']['nasdaq_dir'])
    archive = folder / 'signals/2026-10-09.json'
    r = json.loads(archive.read_text())
    sel, factors = r['selection'], r['snapshot']
    # 离线审计只阻止连续暂停状态写回；选择/倍率/定价/预算算法保持真实执行。
    with patch.object(ni, 'update_pause_streak', return_value=0):
        d = ns.dca_plan(cfg, factors, sel)
        b = ni.build_buys(cfg, {'asof':r['asof']}, sel, factors)
    dc, bc = d['chosen']['code'], b['chosen']['code']
    dm, bm = d['per_etf'][dc]['mult'], b['mult']['mult']
    assert dc.encode() == bc.encode()
    assert struct.pack('!d', dm) == struct.pack('!d', bm)
    evidence = {'input':str(archive), 'daily':{'code':dc, 'mult':dm},
                'intraday':{'code':bc, 'mult':bm}, 'mult_ieee754_hex':struct.pack('!d',dm).hex()}
    for k, text in {'daily':build_brief(cfg, dict(r,dca=d,buys=b))['text'],
                    'intraday':render_text(dict(r,dca=d,buys=b))}.items():
        (folder / f'batch5_render_{k}.txt').write_text(text)
    (folder / 'batch5_real_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    print(json.dumps(evidence,ensure_ascii=False))


if __name__ == '__main__':
    main()
