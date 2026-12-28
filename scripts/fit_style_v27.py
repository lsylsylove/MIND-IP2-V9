"""Personalize sensitivity to presentation and popularity with earlier labeled choices."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.style_v27 import V27, DIM, query, load, tensor, digest, cached
from scripts.train_interest_v25 import Sample, fit, offset
from scripts.refit_v26 import V26

SEEDS = (2713, 5387, 9067)

def read(day):
    split,rows,w,pos = query(day)
    cut = 12 if day <= 14 else 14
    profile = cached(f'prior{cut}',cut)
    uid = load(split,'ctx')[rows,1]
    prior = np.zeros((len(rows),profile.shape[1]),'f')
    ok = uid<len(profile)
    prior[ok] = profile[uid[ok]]
    x = cached(f'current{day}',cut)
    assert len(pos)==len(x)
    return tensor(x),tensor(prior),w,pos

def normalize(x,u):
    # The centered reader vector is exactly zero when no previous choice is available.
    a = x[::61].float().square().mean(0).sqrt().clamp_min(.02)
    ok = u[:,-1]>0
    n = u[:,-1:].expm1()
    length = n/(4+n).sqrt()
    mean = u[:,:-1].sum(0)/length.sum()
    b = (u[ok,:-1]-mean*length[ok]).square().mean(0).sqrt().clamp_min(.015)
    return a,b,mean

def user_vector(u,b,mean):
    n = u[:,-1:].expm1()
    return ((u[:,:-1]-mean*n/(4+n).sqrt())/b).clamp(-5,5)

class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,64))
        self.user = nn.Sequential(nn.Dropout(.20),nn.Linear(128,64,bias=False))
        self.diag = nn.Parameter(torch.zeros(2,64))
        self.control = nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x,u):
        h = self.query(x).float()
        link = (h*self.user(u).float()).sum(-1)/8
        sim = (x*(u.unflatten(-1,(2,64))*self.diag).sum(-2)).sum(-1)/8
        return link,sim,self.control(x).squeeze(-1).float()

def train():
    x,u,w,pos = read(13)
    q = np.r_[0,w.cumsum()]
    sample = Sample(q,load('train','labels')[pos])
    z = tensor(offset(pos)+np.load(V26/'refresh.npy'))
    a,b,mean = normalize(x,u)
    user = user_vector(u,b,mean)
    f = lambda ix: (x[ix].float()/a).clamp(-5,5)
    torch.manual_seed(SEEDS[0])
    idx = sample(8)
    raw = f(idx)
    prod = (raw[:,:,None,:]*user[:,None,:].unflatten(-1,(2,64))).flatten(-2)
    vals = torch.cat([z[idx].unsqueeze(-1),raw,prod],-1)
    c = fit((vals[:,:1]-vals[:,1:]).reshape(-1,193))
    print('Rows',len(w),'T',c[0].item(),'group norms',c[65:].reshape(4,32).norm(dim=1).tolist(),flush=True)
    del idx,raw,prod,vals
    states = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Response().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05,fused=True)
        for epoch in range(7):
            ids = sample(16)
            losses = []
            for r in torch.randperm(len(ids),device='cuda').split(4096):
                ix = ids[r]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    link,sim,background = net(f(ix),user[r,None,:])
                s = z[ix]*c[0]+link+sim+background
                loss = F.softplus(s[:,1:]-s[:,:1]).mean()+.012*(link.square()+sim.square()+background.square()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr'] *= .82
            print(seed,epoch+1,torch.stack(losses).mean().item(),flush=True)
        states.append(net.eval().state_dict())
    torch.save(dict(states=states,a=a,b=b,mean=mean,c=c,seeds=SEEDS,code=digest(Path(__file__)),
                    features=digest(Path('scripts/style_v27.py'))),V27/'model.pt')
    print('GB',torch.cuda.max_memory_allocated()/1.e9,flush=True)

@torch.inference_mode()
def predict(day,shuffle=False):
    ck = torch.load(V27/'model.pt',map_location='cuda',weights_only=True)
    assert ck['code']==digest(Path(__file__)) and ck['features']==digest(Path('scripts/style_v27.py'))
    x,u,w,_ = read(day)
    user = user_vector(u,ck['b'],ck['mean'])
    if shuffle:
        # Shuffle within a bucket of equal history support to isolate reader specificity.
        order = np.argsort(u[:,-1].cpu().numpy(),kind='stable')
        sizes = u[order,-1].cpu().numpy()
        blocks = np.split(order,np.flatnonzero(np.diff(sizes))+1)
        rng = np.random.default_rng(2741)
        alt = torch.zeros_like(user)
        for ix in blocks:
            alt[ix]=user[rng.permutation(ix)]
        user=alt
    owner = tensor(np.repeat(np.arange(len(w),dtype='i'),w))
    c = ck['c']
    nets = []
    for state in ck['states']:
        m = Response().cuda()
        m.load_state_dict(state)
        nets.append(m.eval())
    out = np.empty((len(x),6),'f')
    for i in range(0,len(x),180000):
        sl = slice(i,i+180000)
        a = (x[sl].float()/ck['a']).clamp(-5,5)
        b = user[owner[sl]]
        parts = (a[:,None,:]*b.unflatten(-1,(2,64))*c[65:].view(2,64)).view(-1,2,2,32).sum((1,3))
        lin = parts.sum(-1)
        link,diag,_ = torch.stack([torch.stack(net(a,b)) for net in nets]).mean(0)
        h = link+diag
        out[sl] = (torch.stack([lin,parts[:,0],parts[:,1],h,.5*(h+lin),diag],1)/c[0]).clamp(-.5,.5).cpu().numpy()
    assert np.isfinite(out).all() and not out[(u[owner,-1]==0).cpu().numpy()].any()
    return out

if __name__=='__main__':
    train()
    for d in [14,15]:
        np.save(V27/f'pred_{d}.npy',predict(d))
        print('Saved',d,flush=True)
