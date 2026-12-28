"""Apply the V16 comparison criteria before permitting a new replay."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.hazard_v20 import V20,digest

def select(res):
    valid=[]
    for i in range(len(res['14'])):
        rows=[res[t][i] for t in ('14','15','original')]
        if (min(min(x['gains']+[x['all']['ci95'][0],x['cold']['delta']]) for x in rows)>0
            and min(x['wide']['delta'] for x in rows)>=0
            and res['late'][i]['all']['delta']>0 and res['14'][i]['coldwide']['ci95'][0]>0):
            valid.append(i)
    print('Eligible',valid,flush=True)
    if not valid:return None
    return max(valid,key=lambda i:min(res[t][i]['all']['ci95'][0] for t in ('14','15','original')))

def run():
    res=json.loads((V20/'grid.json').read_text())
    assert all(len(res[k])==12 for k in ('14','15','original','late'))
    i=select(res)
    if i is None:return
    keys=[V20/'hazard.pt',V20/'grid.json',V20.parent/'v16_selected/selection.json',
          Path('src/hazard_v20.cpp'),Path('scripts/hazard_v20.py'),
          Path('scripts/rank_hazard_v20.py'),Path('scripts/benchmark_v17.py'),Path(__file__)]
    cfg=dict(index=i,component=i//2,alpha=(.2,.5)[i%2],dev=res['15'][i]['scores'],
             sha={str(k):digest(k) for k in keys})
    print('Selected',i,cfg['dev'])
    (V20/'choice.json').write_text(json.dumps(cfg,indent=2))

if __name__=='__main__':run()
