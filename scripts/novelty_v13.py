"""How many 'cold' lists remain cold after counting articles seen in residual training?"""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_v13 import V13, SEEDS, metrics, change, load, V12S

def run():
    with np.load(V13/'temporal.npz') as a:
        late=a['val']
        ctx=a['ctx'][late]
        p=a['p']
        rows=np.flatnonzero((load('train','ctx')[:,2]//86400==14)&(np.diff(load('train','ptr'))>2))
        whole=load('train','ptr')
        ids=load('train','cand')[np.repeat(whole[rows]-p[:-1],np.diff(p))+np.arange(p[-1])]
        used=np.repeat(~late,np.diff(p))
        seen=np.bincount(ids[used],minlength=int(ids.max())+1)>0
        labels=a['y'][~used]
        q=np.r_[0,np.diff(p)[late].cumsum()]
        old=a['late']
        cand=ids[~used]
        previous=a['cold'][late]
    cfg=json.loads((V13/'diagnostic_14.json').read_text())[0]
    direct=cfg['alpha']*np.load(V13/'updates_14.npy',mmap_mode='r')[~used,0].astype('f')
    pred=sum(np.load(V13/f'net{s}/late.npy') for s in SEEDS)/len(SEEDS)
    output={}
    for split in ['14_late','test','official_test']:
        if split!='14_late':
            q,cand,ctx=[load(split,k) for k in ('ptr','cand','ctx')]
            if split=='test':
                old=np.load(V12S/'recheck/scores.npy')
                labels=load(split,'labels')
                pred=np.zeros(len(cand),dtype='f')
                use=np.repeat(np.diff(q)>2,np.diff(q))
                pred[use]=sum(np.load(V13/f'net{s}/dev.npy') for s in SEEDS)/len(SEEDS)
                direct=np.zeros_like(pred)
                direct[use]=cfg['alpha']*np.load(V13/'updates_15.npy',mmap_mode='r')[:,0].astype('f')
        w=np.diff(q)
        trained=np.pad(seen,(0,max(0,int(cand.max())+1-len(seen))))
        ratio=np.add.reduceat(trained[cand],q[:-1],dtype=np.int32)/w
        groups=[('all',w>2),('none_seen',(w>2)&(ratio==0)),('majority_new',(w>2)&(ratio<.5)),
                ('majority_seen',(w>2)&(ratio>=.5)),('new_long',(w>40)&(ratio<.5)),('seen_long',(w>40)&(ratio>=.5))]
        if split=='14_late':groups.append(('original_cold',previous))
        if split!='official_test':
            ref=metrics(q,labels,old)[:,0]
            new=metrics(q,labels,old+np.clip(pred,-.6,.6))[:,0]-ref
            scalar=metrics(q,labels,old+np.clip(direct,-.6,.6))[:,0]-ref
        record={}
        for name,m in groups:
            r=dict(n=int(m.sum()),fraction=float(m.sum()/np.sum(w>2)))
            if split!='official_test' and m.sum()>1:
                r.update(network=change(ctx[m,1],new[m]),scalar=change(ctx[m,1],scalar[m]))
            record[name]=r
            print(split,name,r['n'],round(r['fraction'],5),*(round(r[k]['delta'],6) for k in ['network','scalar'] if k in r),flush=True)
        output[split]=record
    (V13/'novelty.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':run()
