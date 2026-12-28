"""Move the V10 conditional fit one day earlier. Evaluate the frozen six-epoch recipe."""
from pathlib import Path
import numpy as np
import json,sys
import torch
from torch.nn.functional import softplus
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_v10 import frame,Calibrator,sample,infer
from scripts.review_v22 import V22,metrics,R,load,change
from scripts.train_interest_v25 import src,feedback,V9,CUTOFF
from scripts.check_v26 import V26,reference,refresh
from scripts.day13_v21 import selection

def frame_for(day):
    rows,p,pos=selection(day)
    ctx=load('train','ctx')[rows]
    return ctx,p,pos,frame(day,'train',pos,np.diff(p),ctx[:,3])
def measure(ctx,p,y,base,delta,cold):
    before=metrics(p,y,base)
    after=metrics(p,y,base+delta)
    gain=after[:,0]-before[:,0]
    w=np.diff(p)
    return dict(base=before.mean(0).tolist(),auc=after[:,0].mean(),all=change(ctx[:,1],gain),
        cold=change(ctx[cold,1],gain[cold]),coldwide=change(ctx[cold&(w>40),1],gain[cold&(w>40)]),
        half_hour=change(ctx[:,2]//1800,gain))

def run():
    torch.manual_seed(3003)
    np.random.seed(3003)
    ctx,p,pos,x=frame_for(13)
    y=load('train','labels')[pos]
    w=np.diff(p)
    rows=np.flatnonzero(ctx[:,2]<CUTOFF)
    late=ctx[:,2]%86400>=17*3600
    future=np.repeat(late,w)
    base=np.load(R/'v21/base13.npy')
    a=np.load(V9/'response_train.npy',mmap_mode='r')[pos,2].astype('f')
    base+=np.clip(.3*a,-.5,.5)
    base+=feedback(src('known'),json.loads((V9/'feedback.json').read_text())['coefs'])
    z=torch.tensor(base,device='cuda')
    feats=torch.tensor(x,device='cuda')
    scale=feats[torch.tensor(np.flatnonzero(np.repeat(ctx[:,2]<CUTOFF,w))[::67],device='cuda')].float().square().mean(0).sqrt().clamp_min(.005).reciprocal()
    net=Calibrator(scale).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.015,fused=True)
    assert json.loads((R/'v10/conditional/best.json').read_text())['epoch']==6
    print('Train',len(rows),'late',sum(late),flush=True)
    for ep in range(6):
        net.train()
        ix=sample(p,y,np.random.permutation(rows),16,ep+412).reshape(-1,17)
        for q in torch.as_tensor(ix,device='cuda').split(4096):
            opt.zero_grad(set_to_none=True)
            pred=net(feats[q])
            s=z[q]+pred
            loss=softplus(s[:,1:]-s[:,:1]).mean()+.002*pred.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        opt.param_groups[0]['lr']*=.86
        print('Epoch',ep+1,flush=True)
    torch.save(net.state_dict(),V26/'shifted_v10.pt')
    def step(x):
        d=.24*x[:,0].astype('f')
        return np.clip(d+.5*infer(net,x),-.6,.6)-np.clip(d,-.6,.6)
    q=np.r_[0,w[late].cumsum()]
    latebase=base[future]+np.clip(.24*x[future,0].astype('f'),-.6,.6)
    out={'evening13':measure(ctx[late],q,y[future],latebase,step(x[future]),np.ones(late.sum(),bool))}
    print('Evening',out['evening13']['all'],flush=True)
    del feats,x
    ctx,p,pos,x=frame_for(14)
    direct,known,prior=np.load(V22/'fixed_14.npy',mmap_mode='r').T
    z=np.load(R/'v13/holdout/base14.npy')+direct+known+prior
    delta=step(x)
    np.save(V26/'shifted_v10_delta.npy',delta)
    c,q,y,w,cold,proxy=reference(14)
    np.testing.assert_array_equal(c,ctx)
    np.testing.assert_array_equal(q,p)
    proxy=refresh(proxy)+.75*np.load(V26/'pred_14.npy',mmap_mode='r')[:,2]
    for name,score in [('v9_direct',z),('v26_temporal',proxy)]:
        out[name]=measure(ctx,p,y,score,delta,cold)
        print(name,out[name]['all'],out[name]['coldwide'],flush=True)
    (V26/'shifted_v10.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
