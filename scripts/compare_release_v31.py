"""Verify dev rank changes and separate history refresh from subsequent model changes."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.review_v22 import get,metrics,load,change,R,V12
from scripts.stage_submission import digest

def check():
    meta=json.loads(Path('output/v31/prediction.json').read_text())
    assert meta['submission_sha256']==digest(Path('output/v31/prediction.zip'))
    p,y,ctx=[load('test',k) for k in ('ptr','labels','ctx')]
    w=np.diff(p)
    z=get(31)
    new=metrics(p,y,z)
    np.testing.assert_allclose(new.mean(0),[meta['local_dev'][k] for k in ('auc','mrr','ndcg5','ndcg10')],atol=1e-10,rtol=0)
    out={}
    for name,s in [('V9_refreshed',get(9)+np.load(V12/'updated_history_delta.npy')),('V12',get(12)),('V26',get(26)),('V27',get(27))]:
        base=metrics(p,y,s)
        dx=new-base
        item={'base':base.mean(0).tolist(),'gains':dx.mean(0).tolist(),'overall':change(ctx[:,1],dx[:,0]),
              'time':change(ctx[:,2]//1800,dx[:,0])}
        for k,mask in [('pairs',w==2),('3-10',(w>=3)&(w<=10)),('11-40',(w>10)&(w<=40)),('41+',w>40)]:
            item[k]=dict(rows=int(mask.sum()),change=float(dx[mask,0].mean()),contribution=float(dx[mask,0].sum()/len(w)))
        out[name]=item
        print(name,item['overall'],'time CI',item['time']['ci95'],flush=True)
    (R/'v31/dev_change.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':check()
