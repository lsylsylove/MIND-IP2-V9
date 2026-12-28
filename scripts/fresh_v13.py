"""Cold transfer control. All supervised ranker updates end before 17:00 on day 14."""
import json,sys,time,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fusion_v13 import FusionData,V13,V9,OUT,digest,extend_neighbor_weights,pair_loss,list_loss,evaluate,load
from scripts.train_context import build_model
from scripts.metrics_v10 import metrics
from scripts.select_v12 import SELECTED, cold_rows
from scripts.residual_v13 import report
WARM=V9.parent/'temporal_fusion_v5'

def make_net(cfg):
    net=build_model(cfg)
    weights=torch.load(WARM/'best.pth',map_location='cuda',weights_only=True)
    # Two extra V6 groups, four V9 groups, and six V13 groups.
    for _ in range(12):weights=extend_neighbor_weights(weights,net.slate_attention)
    for layer in [net.context,net.slate_attention.local]:
        layer[0]=nn.Linear(layer[0].in_features+320,layer[0].out_features,device='cuda')
    net.load_state_dict(weights)
    return net

@torch.inference_mode()
def two_evals(net,train,dev,late,batch):
    net.eval()
    z=torch.empty(len(train.ids),device='cuda')
    for width,ix in train.buckets:
        for chunk in ix[late[ix]].split(min(batch,120000//width)):
            if len(chunk)==0:continue
            _,pos,mask,h,c,_,x,ctx=train.batch(chunk,width)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                score=net(h,c,mask,x,ctx)
            z[pos[mask]]=score[mask]
    _,dev_z=evaluate(net,dev,batch)
    return z[late.repeat_interleave(train.width)].cpu().numpy(),dev_z.cpu().numpy()

def run(seed=4193,epochs=7):
    out=V13/f'fresh{seed}'
    out.mkdir(exist_ok=False)
    cfg=SimpleNamespace(**json.loads((WARM/'config.json').read_text()))
    assert cfg.last_day==11 and not cfg.ip2
    cfg.revisit=cfg.omission=True
    cfg.device='cuda'
    cfg.cache=OUT
    cfg.source=digest(WARM/'best.pth')
    cfg.seed=seed
    cfg.batch=2816
    cfg.budget=200000
    cfg.lr=.0009
    cfg.epochs=epochs
    cfg.code=digest(Path(__file__))
    cfg.training_day=14
    cfg.stop_hour=17
    cfg.out=out
    (out/'config.json').write_text(json.dumps(vars(cfg),default=str,indent=2))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision('high')
    net=make_net(cfg)
    print('Prepared day-11 model',flush=True)
    train=FusionData(cfg,'train',14)
    late=train.ctx[:,2]%86400>=17*3600
    assert late.sum()==49132
    # Refit normalization on the earlier partition only.
    sample=torch.where((~late).repeat_interleave(train.width))[0][::41]
    train.scale=(.45/train.new[sample].float().std(0).clamp_min(.002)).clamp(max=60.)
    train.oldscale=(.6/train.extra[sample].float().std(0).clamp_min(.005)).clamp(max=40.)
    torch.save((train.scale.cpu(),train.oldscale.cpu()),out/'scales.pt')
    dev=FusionData(cfg,'test',15,train.scale)
    dev.oldscale=train.oldscale
    init=two_evals(net,train,dev,late,cfg.batch)
    for d,a in zip([14,15],init):np.save(out/f'initial_{d}.npy',a)
    with np.load(V13/'temporal.npz') as data:
        val=data['val']
        np.testing.assert_array_equal(val,late.cpu().numpy())
        np.testing.assert_array_equal(data['ctx'][:,:3],train.ctx[:,:3].cpu().numpy())
        w=np.diff(data['p'])
        late_set=(data['late'],np.r_[0,w[val].cumsum()],data['y'][np.repeat(val,w)],data['ctx'][val],data['cold'][val])
    p,ctx,y,c=[load('test',k) for k in ('ptr','ctx','labels','cand')]
    test_set=(np.load(SELECTED/'recheck/scores.npy'),p,y,ctx,cold_rows(c,p,15))
    controls=[metrics(a[1],a[2],a[0]) for a in (late_set,test_set)]
    print('Controls',controls[0][:,0].mean(),controls[1][:,0].mean(),flush=True)
    avg=copy.deepcopy(net,{id(buf):buf for buf in net.buffers()}).requires_grad_(False)
    params=list(net.parameters())
    smoothed=list(avg.parameters())
    opt=torch.optim.AdamW(params,lr=cfg.lr,fused=True,weight_decay=.02)
    all_buckets=train.buckets
    subset=[(w,rows[~late[rows]]) for w,rows in all_buckets]
    subset=[(w,r) for w,r in subset if len(r)]
    for ep in range(1,epochs+1):
        net.train()
        t=time.monotonic()
        train.buckets=subset
        total=torch.zeros((),device='cuda')
        n=0
        for i,(ix,_,mask,h,c,y,features,ctx) in enumerate(train.batches(cfg.batch,True,cfg.budget),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(h,c,mask,features,ctx)
                loss=.85*pair_loss(z,y,mask)+.15*list_loss(z,y,mask)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(smoothed,params,.045)
            total+=len(ix)*loss.detach()
            n+=len(ix)
            if i%60==0:print(ep,i,n,total.item()/n,'GiB',torch.cuda.max_memory_reserved()/2**30,flush=True)
        assert n==361319
        train.buckets=all_buckets
        estimates=two_evals(avg,train,dev,late,cfg.batch)
        torch.save(avg.state_dict(),out/f'epoch{ep}.pth')
        for j,(d,scores,data,m) in enumerate(zip([14,15],estimates,(late_set,test_set),controls)):
            np.save(out/f'epoch{ep}_{d}.npy',scores)
            base,p,y,ctx,cold=data
            which=np.repeat(np.diff(p)>2,np.diff(p))
            delta=scores-init[j]
            for a in (.10,.25,.40):
                new=base.copy()
                new[which]+=np.clip(a*delta,-.65,.65)
                r=report(new,m,p,y,ctx,cold)
                print('Score',ep,d,a,*(round(r[k],7) for k in ('delta','cold','long','cold_long')),flush=True)
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(dict(epoch=ep,day=d,weight=a,**r))+'\n')
        opt.param_groups[0]['lr']*=.86
        print('Seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':run()
