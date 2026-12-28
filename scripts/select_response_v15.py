"""Check width-dependent adjustments against multiple fixed baselines."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_response_v15 import data,load,V14,V15,metrics,cold_rows,change,digest
from scripts.select_v12 import adjust,personal,correction,V12

def combine(parts,w,mode):
    width=np.repeat(w,w)
    z=parts[:,1]*np.float32(.15)
    wide=width>40
    z[wide]=.4*parts[wide,6]
    if mode>=1:
        mid=(width>10)&(width<=40)
        z[mid]=.25*parts[mid,1]
    if mode>=2:
        long=width>10
        z[long]+=.15*parts[long,5]
    if mode>=3:
        z[long]+=.20*parts[long,6]
    z[width<=2]=0
    return np.clip(z,-.45,.45)

def unrefreshed(w,cold):
    mask=np.repeat(w>2,w)
    cfg=json.loads((V14.parent/'v12_selected/selection.json').read_text())
    base=np.load(V14.parent/'v11_selected/recheck/scores.npy')
    base[mask]=adjust(base[mask],cfg['personal'],personal('test')[mask],
                      correction(15,json.loads((V12/'linear.json').read_text())),np.repeat(cold,w)[mask],cfg['normal'],cfg['novel'])
    return base+.25*np.load(V14/'net_delta15.npy')

def measure(tag,ctx,p,y,w,cold,z,preds):
    ref=metrics(p,y,z)
    print(tag,ref.mean(0),flush=True)
    results=[]
    for j,pred in enumerate(preds):
        m=metrics(p,y,z+pred)
        d=m[:,0]-ref[:,0]
        r=dict(tag=tag,mode=j,base=ref.mean(0).tolist(),scores=m.mean(0).tolist(),gains=(m-ref).mean(0).tolist())
        for key,group in [('all',w>0),('cold',cold),('wide',w>40),('small',(w>2)&(w<=10)),('medium',(w>10)&(w<=40)),('coldwide',cold&(w>40))]:
            if group.sum()>100:r[key]=change(ctx[group,1],d[group])
        results.append(r)
        print(tag,j,[round(1e6*g) for g in r['gains']],*(round(1e6*r[k]['delta']) for k in ['cold','wide','small','medium']),flush=True)
    return results

def check():
    res={}
    for day in (14,15):
        ctx,p,y,c,w,cold,base=data(day)
        a=np.load(V15/f'parts_{day}.npy',mmap_mode='r')
        preds=[combine(a,w,k) for k in range(4)]
        res[str(day)]=measure(str(day),ctx,p,y,w,cold,base,preds)
        if day==15:
            res['original']=measure('original',ctx,p,y,w,cold,unrefreshed(w,cold),preds)
        else:
            from scripts.bench_v13 import reference
            b=reference(14)
            z=b.base+.25*np.load(V14/'net_delta14.npy')[b.mask]
            np.testing.assert_array_equal(ctx,b.ctx)
            res['late']=measure('late',ctx[b.val],b.ptr,b.labels,w[b.val],cold[b.val],z,[d[b.mask] for d in preds])
    (V15/'checks.json').write_text(json.dumps(res,indent=2))
    options=[]
    for i in range(4):
        rows=[res[t][i] for t in ['14','15','original']]
        if min(min(r['gains']+[r['all']['ci95'][0],r['wide']['delta'],r['cold']['delta']]) for r in rows)>0 and res['late'][i]['all']['delta']>0:
            options.append(i)
    if options:
        chosen=max(options,key=lambda i:min(res[t][i]['all']['ci95'][0] for t in ['14','15','original']))
        print('Selected',chosen)
        keys=[V15/'rank.pt',V15/'checks.json',V14.parent/'v14_selected/selection.json',Path(__file__),
              Path('src/response_v15.cpp'),Path('scripts/response_v15.py'),Path('scripts/audit_response_v15.py')]
        (V15/'choice.json').write_text(json.dumps(dict(mode=chosen,sha={str(k):digest(k) for k in keys}),indent=2))
    else:print('No eligible candidate')
if __name__=='__main__':check()
