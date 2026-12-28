"""Check whether the delayed-response correction transfers in long lists."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.aggregate_v33 import V33
from scripts.compare_v28 import baseline,metrics,get,R
from scripts.compare_transfer import change

def group_stats(ctx,w,base,changed,subset):
    diff=changed-base
    k=subset
    return dict(gain=diff[k].mean(0).tolist(),reader=change(ctx[k,1],diff[k,0]),time=change(ctx[k,2]//1800,diff[k,0]))

def probe():
    table={}
    for day in (14,15):
        ctx,p,y,w,cold,z,late=baseline(day)
        if day==15:z=get(31)
        raw=np.load(V33/f'pred_{day}.npy',mmap_mode='r')
        d=np.zeros_like(z)
        d[np.repeat(w>2,w)]=.2*raw[:,5]
        d[~np.repeat(w>40,w)]=0.
        for tag,b in [(str(day),z)]+([('original',z-np.load(R/'v12/updated_history_delta.npy'))] if day==15 else []):
            old=metrics(p,y,b)
            new=metrics(p,y,b+d)
            assert np.array_equal(old[w<=40],new[w<=40])
            out={}
            for k,mask in [('all',w>2),('wide',w>40),('41-80',(w>40)&(w<=80)),('81+',w>80),
                    ('wide_new',(w>40)&cold),('wide_evening',(w>40)&(ctx[:,2]%86400>=17*3600))]:
                a=group_stats(ctx,w,old,new,mask)
                out[k]=a
                print(tag,k,mask.sum(),np.round(a['gain'],6),np.round(a['time']['ci95'],6),flush=True)
            table[tag]=out
    (V33/'length.json').write_text(json.dumps(table,indent=2))
if __name__=='__main__':probe()
