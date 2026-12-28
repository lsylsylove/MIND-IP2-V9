"""Train only on day 12. Evaluate against fixed references on days 14 and 15."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.response_v15 import V15,V14,ROOT,digest,load
from scripts.rank_session_v14 import sample,metrics,cold_rows,change

def features(day):
    path=V15/f'response_{day}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['sha256']==digest(path) and info['cpp']==digest(Path('src/response_v15.cpp'))
    x=np.load(path,mmap_mode='r')
    assert x.shape[1]==48
    return x

def train():
    torch.manual_seed(1521)
    ctx,p,y=[load('train',k) for k in ['ctx','ptr','labels']]
    w=np.diff(p)
    rows=(ctx[:,2]//86400==12)&(w>2)
    sel=np.repeat(rows,w)
    q=np.r_[0,w[rows].cumsum()]
    y=y[sel]
    a=features(12)
    assert len(a)==len(y)
    x=torch.tensor(a,device='cuda')
    z=torch.tensor(np.load(ROOT/'early.npy',mmap_mode='r')[sel],device='cuda')
    b=np.load(ROOT.parent/'v8/features/evidence_train.npy',mmap_mode='r')
    control=torch.tensor(b[sel,:8],device='cuda')
    scale=x[::67].float().square().mean(0).sqrt().clamp_min(.005)
    norm=control[::67].float().square().mean(0).sqrt().clamp_min(.005)
    rows=np.arange(len(q)-1)
    print('Training rows',len(rows),len(y),flush=True)
    # Estimate global feedback and temperature as nuisance effects. Only the
    # conditional response terms are retained for the full ensemble.
    def gather(idx):
        return torch.cat([z[idx][...,None],(control[idx].float()/norm).clamp(-6,6),
                         (x[idx].float()/scale).clamp(-6,6)],dim=-1)
    ids=torch.tensor(sample(q,y,rows,12,1521).reshape(-1,13),device='cuda')
    t=gather(ids)
    m=(t[:,:1]-t[:,1:]).reshape(-1,57)
    reg=torch.full((57,),.016,device='cuda')
    reg[:9]=.001
    reg[0]=0.
    coef=torch.zeros_like(reg)
    coef[0]=1.
    for _ in range(8):
        prob=torch.sigmoid(-(m@coef))
        grad=reg*coef-(m.T@prob)/len(prob)
        h=torch.diag(reg)+m.T@(m*(prob*(1-prob))[:,None])/len(prob)
        coef-=torch.linalg.solve(h,grad)
    assert torch.isfinite(coef).all() and coef[0]>0
    print('Temperature',coef[0].item(),'conditional norms',coef[9:].reshape(8,6).norm(dim=1).tolist(),flush=True)
    del t,m,ids
    models=[]
    for seed in (1521,5181):
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025,fused=True)
        for ep in range(5):
            ids=torch.tensor(sample(q,y,rows,12,seed+ep).reshape(-1,13),device='cuda')
            losses=[]
            for idx in ids[torch.randperm(len(ids),device='cuda')].split(4096):
                opt.zero_grad(set_to_none=True)
                inp=gather(idx)
                prior=inp[...,:9]@coef[:9]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    d=model(inp[...,9:]).squeeze(-1).float()
                score=prior+d
                loss=nn.functional.softplus(score[:,1:]-score[:,:1]).mean()+.004*d.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.85
            print(seed,ep,torch.stack(losses).mean().item(),flush=True)
        models.append(model.eval())
    torch.save(dict(scale=scale,coef=coef,models=[m.state_dict() for m in models],code=digest(Path(__file__))),V15/'rank.pt')
    return scale,coef,models

@torch.inference_mode()
def predict(models,x):
    scale,coef,nets=models
    out=np.empty((len(x),3),'f')
    for i in range(0,len(x),200000):
        sl=slice(i,i+200000)
        a=(torch.tensor(x[sl],device='cuda').float()/scale).clamp(-6,6)
        d=sum(m(a)-m(torch.zeros_like(a[:1])) for m in nets).flatten()/len(nets)
        # Third branch omits both the raw deviation and the global gradient interaction.
        restricted=(a*coef[9:]).reshape(-1,8,6)[:,:,:4].sum((1,2))
        out[sl]=(torch.stack([a@coef[9:],d,restricted],1)/coef[0]).clamp(-.6,.6).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def evaluate(day,models):
    split='train' if day<15 else 'test'
    ctx,p,y,c=[load(split,k) for k in ['ctx','ptr','labels','cand']]
    w=np.diff(p)
    sel=(ctx[:,2]//86400==day)&(w>2 if day==14 else w>=2)
    ix=np.repeat(sel,w)
    w,ctx,y,c=w[sel],ctx[sel],y[ix],c[ix]
    p=np.r_[0,w.cumsum()]
    cold=cold_rows(c,p,day)&(w>2)
    raw=predict(models,features(day))
    pred=np.zeros((len(c),3),'f')
    pred[np.repeat(w>2,w)]=raw
    np.save(V15/f'delta_{day}.npy',pred)
    if day==14:
        base=np.load(V14.parent/'v13/holdout/base14.npy')+.25*np.load(V14/'net_delta14.npy')
    else:
        assert ix.all()
        base=np.load(V14/'candidate_test.npy')
    ref=metrics(p,y,base)
    print('Baseline',day,ref.mean(0),flush=True)
    assert abs(ref[:,0].mean()-{14:.771390496,15:.806117117}[day])<1.e-8
    results=[]
    for i,name in enumerate(['linear','mlp','restricted']):
        for alpha in [.15,.4,.8]:
            m=metrics(p,y,base+alpha*pred[:,i])
            d=m[:,0]-ref[:,0]
            row=dict(day=day,model=name,alpha=alpha,auc=m[:,0].mean(),gains=(m-ref).mean(0).tolist(),
                     all=change(ctx[:,1],d),cold=change(ctx[cold,1],d[cold]),wide=change(ctx[w>40,1],d[w>40]))
            results.append(row)
            print(day,name,alpha,*[round(row[k]['delta']*1e6,2) for k in ['all','cold','wide']],flush=True)
    (V15/f'metrics_{day}.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    models=train()
    for d in [14,15]:evaluate(d,models)
