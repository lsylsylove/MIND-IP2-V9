"""Train paired prior and posterior heads on returns completed during day 12."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.returns_v33 import frame,V33,STORE,digest,load
SEEDS=(3301,7369,9241)

def head(n):
    return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Dropout(.085),nn.Linear(96,64),
                         nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.before=head(27)
        self.after=head(44)
    def forward(self,x):
        return torch.cat((self.before(x[:,:27]),self.after(x)),1).float()-3.

def train():
    a,b=frame(0,12),frame(1,12)
    ix=np.concatenate((a['ix'],b['ix']))
    ctx=load('train','ctx')
    for d in [a,b]:
        assert (ctx[d['src'],2]<d['time']).all() and (d['time']//86400==12).all()
        assert (ctx[d['src'],2]//86400==12).all()
        np.testing.assert_array_equal(d['ids'],load('train','cand')[d['ix']])
    y=torch.tensor(load('train','labels')[ix],device='cuda',dtype=torch.float32)
    x=torch.tensor(np.concatenate([a['x'],b['x']]),device='cuda').float()
    mean=x.mean(0)
    sd=x.std(0).clamp_min(.003)
    x=((x-mean)/sd).clamp(-6,6)
    print('Train completed occurrences',len(y),'clicks',y.sum().item(),flush=True)
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Estimator().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=True)
        for epoch in range(7):
            losses=[]
            for j in torch.randperm(len(x),device='cuda').split(24576):
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=net(x[j])
                loss=F.binary_cross_entropy_with_logits(pred,y[j,None].expand_as(pred),reduction='none').mean(0)
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            print(seed,epoch+1,torch.stack(losses).mean(0).tolist(),flush=True)
            opt.param_groups[0]['lr']*=.81
        states.append(net.eval().state_dict())
    torch.save(dict(states=states,seeds=SEEDS,mean=mean,sd=sd,code=digest(Path(__file__)),
               data=digest(Path('scripts/returns_v33.py')),cutoff=12),V33/'posterior.pt')

def restore():
    d=torch.load(V33/'posterior.pt',map_location='cuda',weights_only=True)
    assert d['code']==digest(Path(__file__)) and d['data']==digest(Path('scripts/returns_v33.py')) and d['cutoff']==12
    nets=[]
    for state in d['states']:
        m=Estimator().cuda()
        m.load_state_dict(state)
        nets.append(m.eval())
    return nets,d['mean'],d['sd']

@torch.inference_mode()
def score(ck,inputs):
    nets,mean,sd=ck
    results=[]
    for i in range(0,len(inputs),131072):
        x=torch.as_tensor(inputs[i:i+131072],device='cuda').float()
        v=((x-mean)/sd).clamp(-6,6)
        results.append(torch.stack([m(v).sigmoid() for m in nets]).mean(0).cpu().numpy())
    return np.concatenate(results)

def evaluate():
    ck=restore()
    table={}
    for day in (13,14):
        for kind in (0,1):
            data=frame(kind,day)
            pred=score(ck,data['x']).clip(1.e-6,1-1.e-6)
            y=load('train','labels')[data['ix'],None]
            loss=np.where(y,-np.log(pred),-np.log1p(-pred))
            k=f'{day}_{kind}'
            row=dict(rows=len(data['src']),candidates=len(pred),rate=float(y.mean()),
                     estimated=pred.mean(0,dtype='d').tolist(),loss=loss.mean(0,dtype='d').tolist(),
                     information=float((loss[:,0]-loss[:,1]).mean()),rms=float(np.mean(np.diff(pred,axis=1)**2)**.5))
            print(k,row,flush=True)
            table[k]=row
    (V33/'posterior.json').write_text(json.dumps(table,indent=2))
if __name__=='__main__':
    train()
    evaluate()
