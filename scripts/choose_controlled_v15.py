"""Freeze a model only if the early and late controls improve."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.controlled_response_v15 import SEEDS,V15,V14,digest
def choose():
    studies=json.loads((V15/'controlled.json').read_text())
    settings=[(.15,0.),(.35,0.),(.6,0.),(.2,.5),(.35,.5),(.2,1.)]
    options=[]
    for i in range(len(settings)):
        rows=[studies[t][i] for t in ['14','15','original']]
        if min(min(r['gains']+[r['all']['ci95'][0],r['wide']['delta'],r['cold']['delta']]) for r in rows)>0 and studies['late'][i]['all']['delta']>0:
            options.append(i)
    if not options:
        print('No eligible controlled candidate')
        return
    j=max(options,key=lambda i:min(studies[t][i]['all']['ci95'][0] for t in ['14','15','original']))
    a,b=settings[j]
    keys=[V15/'controlled.json',V14.parent/'v14_selected/selection.json',Path(__file__),
          Path('src/response_v15.cpp'),Path('scripts/response_v15.py'),Path('scripts/audit_response_v15.py'),
          Path('scripts/select_response_v15.py'),Path('scripts/support_response_v15.py'),Path('scripts/controlled_response_v15.py'),
          Path('scripts/rank_response_v15.py')]+[V15/f'controlled_{s}.pt' for s in SEEDS]
    if b:keys.append(V15/'rank.pt')
    choice=dict(index=j,controlled=a,prior=b,mode=3,shrink=5.,dev=studies['15'][j]['scores'],
                sha={str(k):digest(k) for k in keys})
    (V15/'choice.json').write_text(json.dumps(choice,indent=2))
    print('Selected',j,choice['dev'])
if __name__=='__main__':choose()
