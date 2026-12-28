"""Evaluate day-14 scores under day-12 fit, and full-dev scores under the same inference rule."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.holdout_v13 import H,V9,selected_rows,indices,load,cold_rows,SELECTED,metrics
from scripts.compare_transfer import change
from scripts.verify_transfer_cutoff import unseen_at_fit


def prepare(day,run):
    split='train' if day==14 else 'test'
    p,c,y,ctx=[load(split,k) for k in ('ptr','cand','labels','ctx')]
    if day==14:
        rows=selected_rows('train',14)
        pos=indices(p,rows)
        ctx=ctx[rows]
        y=y[pos]
        c=c[pos]
        p=np.r_[0,np.diff(p)[rows].cumsum()]
        base=np.load(H/'base14.npy')+(np.load(run/'start14.npy')-np.load(V9.parent/'v6/early.npy',mmap_mode='r')[pos])
    else:base=np.load(SELECTED/'recheck/scores.npy')
    return p,c,y,ctx,base,cold_rows(c,p,day)

def run(seed):
    root=H/f'run{seed}'
    config=json.loads((root/'config.json').read_text())
    assert config['last_day']==12 and not config['ip2']
    check=[]
    for day in [14,15]:
        p,c,y,ctx,z,cold=prepare(day,root)
        ref=metrics(p,y,z)
        w=np.diff(p)
        active=np.repeat(w>2,w)
        # Both days are disjoint from all supervised updates of the new branch.
        train_t=load('train','ctx')[:,2]
        train_p=load('train','ptr')
        fitted=(train_t//86400==config['training_day'])&(np.diff(train_p)>2)
        earlier=unseen_at_fit(train_t,train_p,load('train','cand'),ctx[:,2],p,c,
                              cutoff=(config['last_day']+1)*86400-1,fit_end=int(train_t[fitted].max()))
        if day==14:
            np.testing.assert_array_equal(earlier,cold)
            assert earlier.sum()==396459 and (earlier&(w>40)).sum()==143735
        for ep in range(1,config['epochs']+1):
            delta=np.load(root/f'delta{day}_{ep}.npy')
            for alpha in (.05,.1,.2,.3,.4):
                new=z.copy()
                new[active]+=np.clip(delta*alpha,-.65,.65)
                m=metrics(p,y,new)
                diff=m[:,0]-ref[:,0]
                r=dict(epoch=ep,weight=alpha,day=day,auc=m[:,0].mean(),gains=(m-ref).mean(0).tolist())
                groups=[('all',w>0),('new_vs_fit',earlier&(w>2)),('new_long_vs_fit',earlier&(w>40)),
                        ('new_vs_base',cold&(w>2)),('long',w>40),('short',(w>2)&(w<=10))]
                for key,mask in groups:
                    r[key]=change(ctx[mask,1],diff[mask])
                check.append(r)
                print(day,ep,alpha,*(round(r[k]['delta'],7) for k in ['all','new_vs_fit','new_long_vs_fit','new_vs_base','long','short']),flush=True)
    (root/'transfer.json').write_text(json.dumps(check,indent=2))
    candidates=[]
    for a,b in zip(check[:len(check)//2],check[len(check)//2:]):
        assert a['weight']==b['weight'] and a['epoch']==b['epoch']
        if min(a['new_vs_fit']['ci95'][0],a['new_long_vs_fit']['ci95'][0],b['all']['ci95'][0],
               b['new_vs_fit']['delta'],b['new_long_vs_fit']['delta'],b['long']['delta'],*a['gains'],*b['gains'])>0:
            candidates.append((a,b))
    print('Passed',len(candidates),flush=True)
    (root/'candidates.json').write_text(json.dumps(candidates,indent=2))

if __name__=='__main__':run(int(sys.argv[1]))
