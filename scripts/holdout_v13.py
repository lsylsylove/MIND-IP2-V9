"""Use day 12 for updates and day 14 as a disjoint transfer period after a one-day gap."""
import copy,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.holdout_data_v13 import H
from scripts.fusion_v13 import V9,OUT,Slates,feature_flags,load,CACHE10,selected_rows,indices,digest,extend_neighbor_weights,evaluate,pair_loss,list_loss,histories
from scripts.train_context import build_model
from scripts.select_v12 import SELECTED,cold_rows
from scripts.residual_v13 import report,metrics
WARM=V9.parent/'temporal_fusion_v5'

class Data(Slates):
    def __init__(self,cfg,day,scale=None,train_features=True):
        split='train' if day<=14 else ('test' if day==15 else 'official_test')
        rows=selected_rows(split,day)
        super().__init__(OUT,split,'cuda',row_indices=rows,read_labels=day<=15,**feature_flags(cfg))
        self.positions=pos=indices(load(split,'ptr'),rows)
        raw=np.zeros((len(pos),96),dtype='f2')
        j=0
        for path in [V9.parent/'v8/features'/f'{k}_{split}.npy' for k in ('calibrated','evidence')]+[V9/f'response_{split}.npy']:
            block=np.load(path,mmap_mode='r')
            raw[:,j:j+block.shape[1]]=block[pos]
            j+=block.shape[1]
        assert j==66
        raw[:,66:86]=np.load(CACHE10/f'slate_{day}.npy',mmap_mode='r')
        known=np.load(H/'known_12.npy' if day==12 else V9/f'known_{split}.npy',mmap_mode='r')
        raw[:,86:95]=known if day<=14 else known[pos]
        self.add=torch.tensor(raw,device='cuda')
        assert self.add.isfinite().all()
        if scale is None:
            assert day==12
            scale=(.55/self.add[::61].float().std(0).clamp_min(.005)).clamp(max=40.)
        self.scale=scale
        if day<=15:
            h,cnt,summary=histories(split,{12:11,14:12,15:14}[day],rows)
            self.hist=torch.tensor(h,device='cuda')
            self.ctx[:,3]+=torch.tensor(cnt,device='cuda').int()
            print('Ready',day,self.n,len(pos),summary,flush=True)
    def batch(self,ix,width):
        ix,pos,mask,h,c,y,f,ctx=super().batch(ix,width)
        a=(self.add[pos].float()*self.scale).clamp(-4,4)
        return ix,pos,mask,h,c,y,torch.cat([f,a],dim=-1),ctx

def model(cfg):
    net=build_model(cfg)
    state=torch.load(WARM/'best.pth',map_location='cuda',weights_only=True)
    for _ in range(8):state=extend_neighbor_weights(state,net.slate_attention)
    for seq in (net.context,net.slate_attention.local):
        seq[0]=nn.Linear(seq[0].in_features+192,seq[0].out_features,device='cuda')
    net.load_state_dict(state)
    return net

def fit(seed):
    out=H/f'run{seed}'
    out.mkdir(exist_ok=False)
    cfg=SimpleNamespace(**json.loads((WARM/'config.json').read_text()))
    assert not cfg.ip2 and cfg.last_day==11
    cfg.cache=OUT
    cfg.revisit=cfg.omission=True
    cfg.epochs=5
    cfg.batch=3072
    cfg.budget=204800
    cfg.lr=.0009
    cfg.seed=seed
    cfg.source=digest(WARM/'best.pth')
    cfg.out=out
    cfg.code=digest(Path(__file__))
    cfg.training_day=12
    cfg.first_day=cfg.last_day=12
    (out/'config.json').write_text(json.dumps(vars(cfg),default=str,indent=2))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision('high')
    net=model(cfg)
    train=Data(cfg,12)
    torch.save(train.scale.cpu(),out/'scale.pt')
    hold=Data(cfg,14,train.scale)
    dev=Data(cfg,15,train.scale)
    assert train.n==445817 and hold.n==410451 and dev.n==356345
    init=[]
    controls=[]
    for day,data in [(14,hold),(15,dev)]:
        _,z=evaluate(net,data,cfg.batch)
        z=z.cpu().numpy()
        np.save(out/f'start{day}.npy',z)
        init.append(z)
        p=data.ptr.cpu().numpy()
        y=data.y.cpu().numpy()
        ctx=data.ctx.cpu().numpy()
        cold=cold_rows(data.ids.cpu().numpy(),p,day)
        if day==14:
            base=np.load(H/'base14.npy')+(z-np.load(V9.parent/'v6/early.npy',mmap_mode='r')[data.positions])
            assert cold.sum()==396459
        else:
            base=np.load(SELECTED/'recheck/scores.npy')[data.positions]
        m=metrics(p,y,base)
        controls.append((base,m,p,y,ctx,cold))
        print('Reference',day,m.mean(0),cold.sum(),(cold&(np.diff(p)>40)).sum(),flush=True)
    avg=copy.deepcopy(net,{id(buf):buf for buf in net.buffers()}).requires_grad_(False)
    params=list(net.parameters())
    smooth=list(avg.parameters())
    opt=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=.015,fused=True)
    for ep in range(1,cfg.epochs+1):
        net.train()
        t=time.monotonic()
        n=0
        total=torch.zeros((),device='cuda')
        for step,(ix,_,mask,h,c,y,f,ctx) in enumerate(train.batches(cfg.batch,True,cfg.budget),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                value=net(h,c,mask,f,ctx)
                loss=.85*pair_loss(value,y,mask)+.15*list_loss(value,y,mask)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(smooth,params,.04)
            total+=loss.detach()*len(ix)
            n+=len(ix)
            if step%50==0:
                print(ep,step,n,total.item()/n,round(torch.cuda.max_memory_reserved()/2**30,2),'GiB',flush=True)
        assert n==train.n
        torch.save(avg.state_dict(),out/f'epoch{ep}.pth')
        for j,(day,data) in enumerate([(14,hold),(15,dev)]):
            _,z=evaluate(avg,data,cfg.batch)
            delta=z.cpu().numpy()-init[j]
            np.save(out/f'delta{day}_{ep}.npy',delta)
            base,m,p,y,ctx,cold=controls[j]
            for a in (.1,.25,.4):
                r=report(base+np.clip(a*delta,-.65,.65),m,p,y,ctx,cold)
                print('Result',ep,day,a,*(round(r[k],7) for k in ['delta','cold','long','cold_long']),flush=True)
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(dict(epoch=ep,day=day,weight=a,**r))+'\n')
        print('Seconds',time.monotonic()-t,flush=True)
        opt.param_groups[0]['lr']*=.84
if __name__=='__main__':fit(int(sys.argv[1]))
