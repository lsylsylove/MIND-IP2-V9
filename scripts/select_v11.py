"""Tune the regularization of an earlier-reader correction on two labeled cohorts."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bench_v11 import V10,V11,CACHE,Eval,load,digest
SEEDS=(8129,2163)
SELECTED=V11.parent/'v11_selected'

def adjustment(pred,cold,normal,novel):
    if len(pred)!=len(cold) or cold.dtype!=np.bool_ or not np.isfinite(pred).all():
        raise ValueError('Bad candidate correction')
    out=pred*np.float32(normal)
    out[cold]=pred[cold]*np.float32(novel)
    return np.clip(out,-.55,.55)

def grid(day):
    b=Eval(day)
    cold=np.repeat(b.cold[b.val],b.w[b.val])[b.loc]
    name='late' if day==14 else 'dev'
    pred=sum(np.load(V11/f'net{s}/{name}.npy') for s in SEEDS)/len(SEEDS)
    rows=[]
    for novel in [.4,.6,.8,1.]:
        for normal in [.2,.25,.3,.35,.4]:
            r=b.measure(adjustment(pred,cold,normal,novel))
            print(day,normal,novel,*(round(r[k],7) for k in ('delta','cold','wide','late')),'gains',np.round(r['gains'],6),flush=True)
            rows.append(dict(normal=normal,novel=novel,**r))
    (V11/f'grid_{day}.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    for d in [15,14]:grid(d)
