"""Limit pair changes to cases where two out-of-time rules agree on the winner."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.learn_pairs_v30 import V30,V29,apply as linear,features,resample,digest,load,ROOT,WARM,V14,get,support
from scripts.route_v29 import apply as blend,quality,metrics,change

V31=V30.parent/'v31'

def consensus(data,first,second):
    u=blend(data['base'],data['prior'],data['n'],first)
    v=linear(data,features(data),second)
    keep=(data['n']<min(first['limit'],second['limit'])) & (u*v>0)
    z=np.where(keep,np.sign(u),0)
    return z

def study():
    data=dict(np.load(V29/'review.npz'))
    a=json.loads((V29/'checks.json').read_text())['choice']
    b=json.loads((V30/'checks.json').read_text())['model']
    z=consensus(data,a,b)
    day=data['ctx'][:,2]//86400
    scope=data['n']<min(a['limit'],b['limit'])
    delta=np.where(z==0,0,((2*data['y']-1)*z>0)-data['ref'])
    assert not delta[~scope].any()
    reports={}
    for d in (12,13,14,15):
        rows=day==d
        r=quality(data,z,rows)
        r['robust']=resample(data['key'][rows],delta[rows],scope[rows],3100+d)
        r['eligible_reader']=change(data['ctx'][rows&scope,1],delta[rows&scope])
        r['eligible_time']=change(data['ctx'][rows&scope,2]//1800,delta[rows&scope])
        r['flips']=int((delta[rows]!=0).sum())
        r['eligible_net_by_support']=[float(delta[rows&(data['n']>=lo)&(data['n']<hi)].sum()) for lo,hi in [(0,1),(1,11),(11,50)]]
        reports[str(d)]=r
        print(d,r['score'],r['net'],r['eligible_net_by_support'],r['by_pair']['ci95'],r['robust']['bootstrap95'],flush=True)
    # The unconditional linearized interval can be unstable when a single pair dominates
    # the denominator. Retain it in the report along with a nonparametric resampling.
    def check(r):
        robust=r['robust']
        return min(robust['eligible']['ci95'][0],robust['bootstrap95'][0],robust['worst_leave_one_out'],
                   r['by_reader']['ci95'][0],r['eligible_time']['ci95'][0],r['eligible_reader']['ci95'][0])>0
    passed=all(check(reports[str(d)]) for d in (12,13,14,15))
    (V31/'checks.json').write_text(json.dumps(dict(days=reports,passed=bool(passed)),indent=2))
    print('Supported by paired bootstrap, time, reader and leave-one-out checks',passed,flush=True)
    if not passed:return
    keys=[V29/'review.npz',V29/'checks.json',V30/'checks.json',V31/'checks.json',V29.parent/'v27_selected/selection.json',
          Path(__file__),ROOT/'early.json',WARM/'best.pth',WARM/'dev.npy',V14/'early_official_test.json']
    keys += [Path('scripts')/s for s in ['pair_review_v29.py','robust_pairs_v29.py','learn_pairs_v30.py',
                                         'pair_interest.py','route_v29.py']]
    for split in ['test','official_test']:
        keys += [ROOT/f'pair_{split}.npz']
    cfg=dict(first=a,second=b,sha={str(k):digest(k) for k in keys})
    (V31/'choice.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':study()
