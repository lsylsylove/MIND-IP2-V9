"""Assess the association with article retention on lists longer than 40."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.rank_resize_v19 import V19,inputs,check,digest

def effects(a,w,scale):
    x=np.zeros((len(a),3),'f')
    selected=[25,26,20,17]
    for i in range(0,len(a),500000):
        sl=slice(i,i+500000)
        v=np.clip(a[sl][:,selected].astype('f')/scale,-4,4)
        x[sl,0]=-.5*(v[:,0]+v[:,1])
        x[sl,1]=-.5*(v[:,2]+v[:,3])
        x[sl,2]=-.25*v.sum(1)
    out=np.zeros((w.sum(),3),'f')
    out[np.repeat(w>2,w)]=x
    out[np.repeat(w<=40,w)]=0
    return out

def build(split,ix,w,cold):
    day=14 if split=='train' else 15
    scale=np.array(json.loads((V19/'scale.json').read_text()),'f')
    a=effects(inputs(day),w,scale)
    np.save(V19/f'wide_{day}.npy',a)
    return [a[:,i]*alpha for i in range(3) for alpha in (.025,.06,.12)]

def run():
    scale=inputs(12)[::31][:,[25,26,20,17]].astype('f').std(0)
    assert (scale>.001).all()
    (V19/'scale.json').write_text(json.dumps(scale.tolist()))
    res=check(build,'wide_v19')
    (V19/'wide.json').write_text(json.dumps(res,indent=2))
    eligible=[]
    for i in range(9):
        rows=[res[t][i] for t in ('14','15','original','late')]
        assert all(x['small']['delta']==0 and x['medium']['delta']==0 for x in rows)
        if (min(min(x['gains']+[x['wide']['ci95'][0]]) for x in rows[:3])>0 and
            rows[3]['wide']['delta']>0 and rows[0]['coldwide']['ci95'][0]>0):eligible.append(i)
    print('Eligible long-list variants',eligible)
    if not eligible:return
    i=max(eligible,key=lambda i:min(res[t][i]['wide']['ci95'][0] for t in ('14','15','original')))
    keys=[V19/'scale.json',V19/'wide.json',V19.parent/'v16_selected/selection.json',Path(__file__),
          Path('src/resize_v19.cpp'),Path('scripts/resize_v19.py'),Path('scripts/rank_resize_v19.py'),
          Path('scripts/benchmark_v17.py'),Path('scripts/diagnose_resize_v19.py')]
    cfg=dict(index=i,study='wide',component=i//3,alpha=(.025,.06,.12)[i%3],
             dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
    print('Selected',i,cfg['dev'])
    (V19/'choice_wide.json').write_text(json.dumps(cfg,indent=2))

if __name__=='__main__':run()
