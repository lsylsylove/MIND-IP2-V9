"""Calibrate preferences on the first part of day 14, then measure late returns."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v9 import Benchmark,V9,V8,load,adjust,digest,SELECTED
from scripts.residual_tree import sample,row_auc
from scripts.fusion_v9 import SOURCE


def fit(b,x):
    # Draw an equal number of comparisons per earlier impression.
    train=(b.ctx[:,2]%86400<17*3600)
    ix=sample(b.p,b.y,np.flatnonzero(train),8,7301).reshape(-1,9)
    x=x[ix,:7].astype('f')
    logits=b.base[ix]
    a=np.concatenate([logits[:,:,None],x],2)
    dx=(a[:,:1]-a[:,1:]).reshape(-1,a.shape[-1]).astype('d')
    reg=np.array([0]+[.00025]*7)
    def objective(w):
        z=dx@w
        return np.logaddexp(0.,-z).mean()+.5*reg@w**2,reg*w-expit(-z)@dx/len(dx)
    r=minimize(objective,np.r_[1.,np.zeros(7)],method='L-BFGS-B',jac=True,tol=1.e-10)
    if not r.success or r.x[0]<=0:raise ValueError(r)
    return (r.x[1:]/r.x[0]).tolist()

def feedback(x,coefs):
    if len(coefs)!=7 or x.shape[1]!=9:raise ValueError('Expected seven reader coefficients')
    out=np.zeros(len(x),np.float32)
    for i in range(0,len(x),500000):
        sl=slice(i,i+500000)
        for j,k in enumerate(coefs):out[sl]+=np.float32(k)*x[sl,j].astype('f')
    return np.clip(out,-.8,.8)

def combine(base,multi,response,personal,fusion_delta,alpha,beta,amount):
    z=adjust(base,multi,response,[0.,0.,alpha]+[0.]*15)
    z[multi]+=np.float32(beta)*personal[multi]
    if amount:z[multi]+=np.float32(amount)*fusion_delta[multi]
    if not np.isfinite(z).all():raise ValueError('Nonfinite scores')
    return z

def experiment():
    results=[]
    for temporal in [True,False]:
        b=Benchmark(temporal)
        x=np.load(V9/f'known_{b.split}.npy',mmap_mode='r')
        q=np.load(V9/f'response_{b.split}.npy',mmap_mode='r')[b.valid]
        if temporal:
            coefs=fit(b,x)
            print('Fitted',coefs,flush=True)
            (V9/'feedback.json').write_text(json.dumps(dict(coefs=coefs),indent=2))
            ix=[0.]
            delta=None
        else:
            ix=[0.,.4]
            delta=np.load(V9/'fusion/dev.npy')-np.load(SOURCE/'dev.npy')
        personal=feedback(x,coefs)
        for amount in ix:
            for alpha in [.0,.30,.42]:
                for beta in [0.,.35,.65,1.]:
                    z=combine(b.base,b.multi,q,personal,delta,alpha,beta,amount)
                    m=b.measure(z,True)
                    print(b.split,amount,alpha,beta,*(round(m[k],7) for k in ('auc','delta','cold','late','wide','empty','mrr')),flush=True)
                    results.append(dict(split=b.split,amount=amount,alpha=alpha,beta=beta,**m))
        (V9/'joint_grid.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':experiment()
