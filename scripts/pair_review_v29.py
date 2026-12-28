"""Check small-support two-candidate lists against previous frozen neural scores."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.study_pairs_v13 import OUT,ROOT,margins,combine,signals,load,change
from scripts.pair_interest import preceding_mean
from scripts.hazard_v20 import WARM,V14
from scripts.review_v22 import get
V29=ROOT.parent/'v29'
def support(key,time):
    order=np.lexsort((time,key))
    k,t=key[order],time[order]
    i=np.arange(len(k))
    group=np.r_[True,k[1:]!=k[:-1]]
    tie=group.copy()
    tie[1:] |= t[1:]!=t[:-1]
    count=np.empty_like(i)
    count[order]=np.maximum.accumulate(tie*i)-np.maximum.accumulate(group*i)
    return count

def review():
    with np.load(OUT.parent/'pair_interest/data.npz') as data:
        ctx,c,x,y,names,pos=(data[k] for k in ['ctx','c','x','y','names','pos'])
    t,cand,ev=signals(OUT,['train','test'])
    np.testing.assert_array_equal(c,cand)
    raw=margins(t,c,x,names.tolist())
    day=t//86400
    old=combine(raw,*ev[1],10.)
    def col(key,k):
        a=np.concatenate([load(s,key)[pos[sel],k].astype('d') for s,sel in [('train',day<15),('test',day==15)]])
        return a[:,0]-a[:,1]
    base=old-.5*col('exposure',14)+.1*col('omission',1)
    early=np.concatenate([np.load(root,mmap_mode='r')[pos[sel]] for root,sel in [(ROOT/'early.npy',day<15),(WARM/'dev.npy',day==15)]])
    prior=early[:,0]-early[:,1]
    dev=get(27)[pos[day==15]]
    key=c[:,0].astype('int64')*1000000+c[:,1]
    n=support(key,t)
    truth=2*y-1
    acc=lambda s:(s*truth>0)+.5*(s==0)
    ref=acc(base)
    actual=((dev[:,0]>dev[:,1])|((dev[:,0]==dev[:,1])&(pos[day==15,0]<pos[day==15,1])))==y[day==15]
    use=day==15
    print('Dev',ref[use].mean(),actual.mean(),'mismatched non-tie',np.sum((ref[use]!=actual)&(base[use]!=0)))
    ref[use]=actual
    assert abs(actual.mean()-.7638875086952202)<1.e-10
    for d in [12,13,14,15]:
        for lo,hi in [(0,1),(1,11),(11,51),(51,201),(201,10000000)]:
            sel=(day==d)&(n>=lo)&(n<hi)
            print(d,lo,sel.sum(),*(round(r[sel].mean(),4) for r in (ref,acc(prior),acc(raw),acc(-col('exposure',14)) )),flush=True)
    np.savez(V29/'review.npz',ctx=ctx,c=c,y=y,key=key,pos=pos,prior=prior,n=n,base=base,ref=ref,raw=raw,signed=ev[1][0],returns=ev[1][1])

if __name__=='__main__':review()
