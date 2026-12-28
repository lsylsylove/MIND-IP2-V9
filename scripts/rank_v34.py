"""Estimate the incremental value of inferred click mass from completed revisits."""
from pathlib import Path
import numpy as np
import sys,torch
from torch.nn.functional import softplus
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.aggregate_v34 import V34,read,digest,CPP
from scripts.rank_v33 import fit,Sample,tensor,examples,Net
from scripts.compare_v28 import compare

SEEDS=(3469,6481,5617)
SCALES=(.2,.45,.75)
def train():
    w,y,z,ctl=examples()
    x=tensor(read(13))
    print('Training rows',len(w),len(z),flush=True)
    sample=Sample(np.r_[0,w.cumsum()],y)
    def scale(m):
        return m[::41].float().square().mean(0).sqrt().clamp_min(.001)
    sc,sx=scale(ctl),scale(x)
    def val(m,s,ix):return (m[ix].float()/s).clamp(-5.,5.)
    torch.manual_seed(SEEDS[0])
    ix=sample(10)
    v=torch.cat((z[ix][...,None],val(ctl,sc,ix),val(x,sx,ix)),2)
    m=(v[:,:1]-v[:,1:]).reshape(-1,90)
    del v
    c=fit(m)
    wide=fit(m[tensor(np.repeat(w>40,10))],c)
    print('Temperature',c[0].item(),'norms',c[58:].view(2,16).norm(dim=1).tolist(),flush=True)
    del m
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Net().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.025,fused=True)
        for ep in range(6):
            ix=sample(16)
            losses=[]
            for group in torch.randperm(len(ix),device='cuda').split(4096):
                r=ix[group]
                opt.zero_grad(set_to_none=True)
                base=c[0]*z[r]+val(ctl,sc,r)@c[1:58]
                with torch.autocast('cuda',dtype=torch.bfloat16):delta=model(val(x,sx,r))
                pred=base+delta.sum(-1)
                loss=softplus(pred[:,1:]-pred[:,:1]).mean()+.018*delta.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            opt.param_groups[0]['lr']*=.83
            print(seed,ep+1,torch.stack(losses).mean().item(),flush=True)
        states.append(model.eval().state_dict())
    torch.save(dict(c=c,wide=wide,sx=sx,states=states,seeds=SEEDS,code=digest(Path(__file__)),cpp=digest(CPP),
                    posterior=digest(V34/'posterior.pt')),V34/'model.pt')
    print('Allocated GB',torch.cuda.max_memory_allocated()/1.e9,flush=True)

@torch.inference_mode()
def predict(day):
    ck=torch.load(V34/'model.pt',map_location='cuda',weights_only=True)
    assert ck['code']==digest(Path(__file__)) and ck['cpp']==digest(CPP) and ck['posterior']==digest(V34/'posterior.pt')
    x=read(day)
    c,a=ck['c'],ck['wide']
    nets=[]
    for state in ck['states']:
        net=Net().cuda()
        net.load_state_dict(state)
        nets.append(net.eval())
    def pred(x):return sum(m(x) for m in nets)/len(nets)
    out=np.empty((len(x),8),'f')
    for start in range(0,len(x),180000):
        sl=slice(start,start+180000)
        v=(tensor(x[sl]).float()/ck['sx']).clamp(-5.,5.)
        link=(pred(v)-pred(v*0))/c[0]
        lin=(v*c[58:]).view(-1,2,16).sum(-1)/c[0]
        wide=(v*a[58:]).view(-1,2,16).sum(-1)/a[0]
        focused=v.clone().view(-1,2,16)
        focused[:,:,[0,1,2,13,14]]=0
        effect=(focused.view(-1,32)*c[58:]).view(-1,2,16).sum(-1)/c[0]
        y=torch.stack([lin[:,0],lin[:,1],lin.sum(1),link[:,0],link[:,1],link.sum(1),wide.sum(1),effect.sum(1)],1)
        out[sl]=y.clamp(-.45,.45).cpu().numpy()
    assert np.isfinite(out).all()
    return out

if __name__=='__main__':
    train()
    for d in (14,15):
        np.save(V34/f'pred_{d}.npy',predict(d))
        print('Saved',d,flush=True)
    compare(V34,SCALES,[Path(__file__),Path('scripts/aggregate_v34.py'),Path('scripts/retention_v34.py'),Path('scripts/rank_v33.py'),CPP,
                      V34/'posterior.pt',V34.parent/'v31_selected/selection.json'],cols=8)
