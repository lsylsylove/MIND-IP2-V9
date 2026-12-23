"""Project pre-period reader histories onto several training-only bases."""
from pathlib import Path
import json,sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.residual_tree import ROOT,OUT,load
from scripts.stage_submission import digest
V9=ROOT.parent/'v9'

@torch.inference_mode()
def build():
    torch.set_float32_matmul_precision('highest')
    # Unique histories are not required. All fitting examples precede the cutoff.
    src=load('train','hist')
    ref=load('train','ctx')[:,2]//86400<=11
    sample=torch.tensor(src[np.flatnonzero(ref)[:120000]],device='cuda')
    meta=torch.tensor(np.load(OUT/'meta.npy'),device='cuda',dtype=torch.long)
    freq=torch.bincount(sample.ravel().long(),minlength=len(meta)).float()
    freq[0]=0
    freq/=freq.sum()
    def mean_hist(v,h):
        return torch.cat([F.normalize(v[q].sum(1),dim=-1) for q in h.split(2048)])
    def basis(v,width):
        v=F.normalize(v-freq@v,dim=-1)
        v[0]=0
        a=mean_hist(v,sample)
        d,u=torch.linalg.eigh(a.T@a/len(a))
        proj=v@(u[:,-width:]*(d[-width:]+1.e-5).pow(-.33))
        return proj
    semantic=[]
    for key in ('semantic','bge'):
        v=torch.tensor(np.load(OUT/(key+'.npy')),device='cuda',dtype=torch.float32)
        semantic.append(F.normalize(v-freq@v,dim=1))
    text=basis(torch.cat(semantic,1),64)
    tags=torch.cat([F.one_hot(torch.unique(meta[:,j],return_inverse=True)[1]).float() for j in [0,1]],-1)
    topic=basis(tags,32)
    def profiles(h):
        return torch.cat([mean_hist(text,h),mean_hist(topic,h),mean_hist(text,h[:,-10:])],1)
    mu=profiles(sample).mean(0)
    print('Fit',len(sample),text.shape,topic.shape,flush=True)
    for split in ['train','test','official_test']:
        hist=load(split,'hist')
        path=V9/f'profiles_{split}.npy'
        assert not path.exists()
        dst=np.lib.format.open_memmap(path.with_suffix('.partial.npy'),mode='w+',dtype=np.float32,shape=(len(hist),160))
        for start in range(0,len(hist),32768):
            h=torch.tensor(hist[start:start+32768],device='cuda')
            val=profiles(h)-mu
            val[h[:,-1]==0]=0
            dst[start:start+len(h)]=torch.cat([F.normalize(x,dim=1) for x in val.split([64,32,64],dim=1)],1).cpu().numpy()
        dst.flush()
        assert np.isfinite(dst).all()
        path.with_suffix('.partial.npy').replace(path)
        print(split,dst.shape,digest(path),flush=True)
if __name__=='__main__':build()
