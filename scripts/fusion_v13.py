"""Fine-tune the full candidate-aware V9 ranker using out-of-time feedback from days 9–13."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,copy,time
import torch
import numpy as np
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fusion_v9 import extended,V9,OUT,load,digest,feature_flags,evaluate,extend_neighbor_weights,pair_loss,list_loss
from scripts.temporal_v12 import histories
from scripts.build_v10 import CACHE as CACHE10
from scripts.collaborative_v11 import CACHE as CACHE11
from scripts.predict_v10 import indices
from src.slates import Slates
V13=V9.parent/'v13'
SOURCE=V9/'fusion'

def expanded(cfg):
    net,_=extended(cfg)
    weights=torch.load(SOURCE/'best.pth',map_location='cuda',weights_only=True)
    for _ in range(6):
        weights=extend_neighbor_weights(weights,net.slate_attention)
    for layer in [net.context,net.slate_attention.local]:
        layer[0]=nn.Linear(layer[0].in_features+192,layer[0].out_features,device='cuda')
    net.load_state_dict(weights)
    return net

def selected_rows(split,day):
    days=load(split,'ctx')[:,2]//86400
    return np.flatnonzero((days==day)&(np.diff(load(split,'ptr'))>2))

class FusionData(Slates):
    def __init__(self,cfg,split,day,scale=None):
        rows=selected_rows(split,day)
        self.rows=rows
        super().__init__(OUT,split,'cuda',row_indices=rows,read_labels=split!='official_test',**feature_flags(cfg))
        self.positions=pos=indices(load(split,'ptr'),rows)
        np.testing.assert_array_equal(self.ids.cpu().numpy(),load(split,'cand')[pos])
        print('Base ready',day,self.n,len(pos),flush=True)
        oldscale=torch.load(SOURCE/'scale.pt',map_location='cuda',weights_only=True)
        def full(path):
            return torch.as_tensor(np.load(path,mmap_mode='r')[pos],device='cuda')
        a=torch.cat([full(V9.parent/'v8/features'/f'{key}_{split}.npy') for key in ('calibrated','evidence')]+[full(V9/f'response_{split}.npy')],-1)
        self.oldscale=oldscale
        self.extra=a
        pieces=[]
        for path in [CACHE10/f'slate_{day}.npy',CACHE11/f'collab_{day}.npy',
                     V9.parent/f'v12/personal_{day}.npy',V13/f'updates_{day}.npy']:
            block=np.load(path,mmap_mode='c')
            assert len(block)==len(pos)
            pieces.append(torch.from_numpy(block).cuda())
        known=np.load(V9/f'known_{split}.npy',mmap_mode='r')
        known=known if split=='train' else known[pos]
        assert known.shape==(len(pos),9)
        pieces.append(torch.tensor(known[:,:8],device='cuda',dtype=torch.float16))
        self.new=torch.cat(pieces,-1)
        assert self.new.shape==(len(pos),96) and self.new.isfinite().all()
        if scale is None:
            assert split=='train' and day==14
            scale=(.45/self.new[::41].float().std(0).clamp_min(.002)).clamp(max=60.)
        self.scale=scale
        if split!='official_test':
            h,cnt,summary=histories(split,12 if split=='train' else 14,rows)
            self.hist=torch.tensor(h,device='cuda')
            self.ctx[:,3]+=torch.tensor(cnt,device='cuda').int()
            print('Refreshed',day,summary,flush=True)
    def batch(self,ix,width):
        ix,pos,mask,h,c,y,f,ctx=super().batch(ix,width)
        a=self.extra[pos].float()*self.oldscale
        b=(self.new[pos].float()*self.scale).clamp(-4,4)
        x=torch.cat([a[...,:59],a[...,60:65]],-1).clamp(-4,4)
        return ix,pos,mask,h,c,y,torch.cat([f,x,b],-1),ctx

def fit(tag,seed,epochs=7):
    out=V13/tag
    out.mkdir(exist_ok=False)
    cfg=SimpleNamespace(**json.loads((SOURCE/'config.json').read_text()))
    cfg.device='cuda'
    cfg.cache=OUT
    cfg.out=out
    cfg.epochs=epochs
    cfg.batch=3072
    cfg.budget=245760
    cfg.seed=seed
    cfg.ema=.96
    cfg.lr=.00033
    cfg.first_day=14
    cfg.extend_from=str(SOURCE)
    cfg.source=digest(SOURCE/'best.pth')
    cfg.code=digest(Path(__file__))
    (out/'config.json').write_text(json.dumps(vars(cfg),default=str,indent=2))
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    np.random.seed(seed)
    print('Loading fusion ranker',seed,flush=True)
    net=expanded(cfg)
    train=FusionData(cfg,'train',14)
    torch.save(train.scale.cpu(),out/'scale.pt')
    dev=FusionData(cfg,'test',15,train.scale)
    print('Loaded GPU',torch.cuda.max_memory_reserved()/2**30,flush=True)
    assert train.n==410451 and dev.n==356345
    before,z=evaluate(net,dev,cfg.batch)
    np.save(out/'start.npy',z.cpu().numpy())
    print('Original',before,flush=True)
    avg=copy.deepcopy(net,{id(buf):buf for buf in net.buffers()}).requires_grad_(False)
    params=list(net.parameters())
    smoothed=list(avg.parameters())
    opt=torch.optim.AdamW(params,lr=cfg.lr,fused=True,weight_decay=.015)
    for ep in range(epochs):
        net.train()
        t=time.monotonic()
        n=0
        total=torch.zeros((),device='cuda')
        for step,(ix,_,mask,h,c,y,features,ctx) in enumerate(train.batches(cfg.batch,True,cfg.budget),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(h,c,mask,features,ctx)
                loss=.85*pair_loss(z,y,mask)+.15*list_loss(z,y,mask)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(smoothed,params,1-cfg.ema)
            n+=len(ix)
            total+=loss.detach()*len(ix)
            if step==1 or step%50==0:
                print('Epoch',ep+1,step,n,total.item()/n,int(n/(time.monotonic()-t)),'rows/s',torch.cuda.max_memory_reserved()/2**30,'GiB',flush=True)
        assert n==train.n
        report,z=evaluate(avg,dev,cfg.batch)
        report.update(epoch=ep+1,train_rows=n,seconds=time.monotonic()-t,loss=total.item()/n)
        print('Eval',json.dumps(report),flush=True)
        torch.save(avg.state_dict(),out/f'epoch{ep+1}.pth')
        np.save(out/f'dev{ep+1}.npy',z.cpu().numpy())
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        opt.param_groups[0]['lr']*=.85
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
