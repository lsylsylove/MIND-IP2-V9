"""Fine-tune a V6 ranker on days with chronological V8 and V9 signals."""
from pathlib import Path
import argparse,json,sys,time,copy
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.profiles_v9 import ROOT,V9,OUT,load,digest
from scripts.train_context import build_model,evaluate,audit_expansion
from src.context_ranker import extend_neighbor_weights,pair_loss,list_loss
from src.slates import Slates,feature_flags
SOURCE=V9.parent/'fusion_revisit_v6'


def extended(cfg):
    model=build_model(cfg)
    state=torch.load(SOURCE/'best.pth',map_location=cfg.device,weights_only=True)
    expanded=state
    for _ in range(4):
        expanded=extend_neighbor_weights(expanded,model.slate_attention)
    for seq in (model.context,model.slate_attention.local):
        seq[0]=nn.Linear(seq[0].in_features+128,seq[0].out_features,device=cfg.device)
    model.load_state_dict(expanded)
    return model,state


class ExtendedData(Slates):
    def __init__(self,cfg,split,scale=None,span=None):
        super().__init__(OUT,split,cfg.device,read_labels=split!='official_test',row_range=span,**feature_flags(cfg))
        ptr=load(split,'ptr')
        sl=slice(None) if span is None else slice(ptr[span[0]],ptr[span[1]])
        def tensor(path):
            return torch.from_numpy(np.load(path,mmap_mode='c')[sl]).to(cfg.device)
        self.extra=[tensor(V9.parent/'v8/features'/f'{key}_{split}.npy') for key in ('calibrated','evidence')]
        if cfg.readers:
            self.extra.append(tensor(V9/f'response_{split}.npy'))
        if scale is None:
            if split!='train':raise ValueError('Need training scale')
            # Only statistics of the training prefix are used to set input scales.
            sample=torch.arange(0,len(self.ids),157,device=cfg.device)
            frame=torch.cat([v[sample].float() for v in self.extra],1)
            scale=(.6/frame.std(0).clamp_min(.005)).clamp(max=40.)
        self.scale=scale
        if split=='train':
            day=self.ctx[:,2]//86400
            self.buckets=[(w,i[(day[i]>=12)&(day[i]<=14)&(self.width[i]>2)]) for w,i in self.buckets]
            self.buckets=[(w,i) for w,i in self.buckets if len(i)]

    def batch(self,ix,width):
        ix,pos,mask,h,c,y,features,ctx=super().batch(ix,width)
        x=torch.cat([v[pos] for v in self.extra],-1).float()*self.scale
        if x.shape[-1]==66:
            x=torch.cat([x[...,:59],x[...,60:65]],-1)
        elif x.shape[-1]==48:x=nn.functional.pad(x,(0,16))
        if x.shape[-1]!=64: raise ValueError(x.shape)
        return ix,pos,mask,h,c,y,torch.cat([features,x.clamp(-4,4)],-1),ctx


def fit(run,epochs,readers,seed,lr,batch,budget):
    out=V9/run
    out.mkdir(exist_ok=False)
    cfg=SimpleNamespace(**json.loads((SOURCE/'config.json').read_text()))
    cfg.device='cuda'
    cfg.cache=OUT
    cfg.readers=readers
    cfg.seed=seed
    cfg.lr=lr
    cfg.batch=batch
    cfg.budget=budget
    cfg.epochs=epochs
    cfg.ema=.97
    cfg.decay=.80
    cfg.pair_mix=.8
    cfg.out=out
    cfg.source=digest(SOURCE/'best.pth')
    cfg.extend_from=str(SOURCE)
    cfg.shard_rows=0
    cfg.route_aware=True
    cfg.first_day=12
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision('high')
    (out/'config.json').write_text(json.dumps(vars(cfg),indent=2,default=str))
    print('Preparing GPU data',vars(cfg),flush=True)
    model,state=extended(cfg)
    train=ExtendedData(cfg,'train')
    torch.save(train.scale.cpu(),out/'scale.pt')
    print('Training on GPU',sum(len(i) for _,i in train.buckets),flush=True)
    dev=ExtendedData(cfg,'test',train.scale)
    before,actual=evaluate(model,dev,1536)
    expected=torch.tensor(np.load(SOURCE/'dev.npy'),device='cuda')
    audit=audit_expansion(model,dev,SimpleNamespace(**json.loads((SOURCE/'config.json').read_text())),state,
                          actual,expected,'cuda',added=4)
    print('Source check',before,audit,flush=True)
    assert audit['mean_bf16_error']<.001
    (out/'warm_start.json').write_text(json.dumps(audit,indent=2))
    del state,actual,expected
    avg=copy.deepcopy(model,{id(buf):buf for buf in model.buffers()}).requires_grad_(False)
    params=list(model.parameters())
    averaged=list(avg.parameters())
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    best=-1
    for ep in range(1,epochs+1):
        clock=time.monotonic()
        model.train()
        count=0
        total=torch.zeros((),device='cuda')
        for step,(ix,_,mask,h,c,y,ex,ctx) in enumerate(train.batches(batch,True,budget),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=model(h,c,mask,ex,ctx)
                loss=cfg.pair_mix*pair_loss(z,y,mask)+(1-cfg.pair_mix)*list_loss(z,y,mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(averaged,params,1-cfg.ema)
            count+=len(ix)
            total+=loss.detach()*len(ix)
            if step==1 or step%100==0:
                print(ep,step,count,'loss',round(total.item()/count,6),'rows/s',int(count/(time.monotonic()-clock)),
                      'GiB',round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
        assert count==1278076
        report,z=evaluate(avg,dev,batch)
        report.update(epoch=ep,train_rows=count,loss=total.item()/count,seconds=time.monotonic()-clock)
        print(json.dumps(report),flush=True)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        if report['nonpair_auc']>best:
            best=report['nonpair_auc']
            torch.save(avg.state_dict(),out/'best.pth')
            np.save(out/'dev.npy',z.cpu().numpy())
            (out/'best.json').write_text(json.dumps(report,indent=2))
        opt.param_groups[0]['lr']*=cfg.decay

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='fusion')
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--readers',action='store_true')
    p.add_argument('--seed',type=int,default=119)
    p.add_argument('--lr',type=float,default=.00065)
    p.add_argument('--batch',type=int,default=3072)
    p.add_argument('--budget',type=int,default=230000)
    fit(**vars(p.parse_args()))
