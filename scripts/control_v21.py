"""Replay the temporal V16 rule for day 13 and check the archived day-14 reference."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.day13_v21 import CACHE,selection,load,digest,V21,ROOT,metrics
from scripts.select_v10 import cold_rows
from scripts.replay_session_v14 import restore as session_model,predict as session_predict
from scripts.audit_response_v15 import pieces,restore
from scripts.controlled_response_v15 import network,tensor,SEEDS,V15
from scripts.select_response_v15 import combine
from scripts.replay_response_v15 import correction
V16=ROOT.parent/'v16'

def cached(tag):
    path=CACHE/f'v{tag}_13.npy'
    assert json.loads(path.with_suffix('.json').read_text())['sha256']==digest(path)
    return np.load(path,mmap_mode='r')

@torch.inference_mode()
def curve(x,w,cold,ix):
    a=pieces(x,restore())
    raw=combine(a,w,3)
    s=np.expm1(np.load(ROOT.parent/'v8/features/evidence_train.npy',mmap_mode='r')[ix,4].astype('f')*5)
    raw*=s/(s+5.)
    nets=[]
    for seed in SEEDS:
        d=torch.load(V15/f'controlled_{seed}.pt',map_location='cuda',weights_only=True)
        m=network(32)
        m.load_state_dict(d['state'])
        nets.append((m.eval(),d['scale'],d['temp']))
    p=np.empty(len(x),'f')
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        a=tensor(x[sl]).float().reshape(-1,8,6)[:,:,:4].reshape(-1,32)
        vals=sum((m((a/s).clamp(-6,6))-m(torch.zeros_like(a[:1])))/t for m,s,t in nets)/len(nets)
        p[sl]=vals.flatten().clamp(-.6,.6).cpu().numpy()
    return correction(json.loads((V15/'choice.json').read_text()),cold,w,p,raw)

@torch.inference_mode()
def paired(x,w,cold):
    d=torch.load(V16/'pairs.pt',map_location='cuda',weights_only=True)
    z=np.empty(len(x),'f')
    for start in range(0,len(x),250000):
        sl=slice(start,start+250000)
        a=(tensor(x[sl]).float()/d['scale']).clamp(-6,6)
        a.reshape(-1,4,8)[:,:,5:]=0
        z[sl]=((a@d['coef'][97:])/d['coef'][0]).clamp(-.5,.5).cpu().numpy()
    return np.where(np.repeat((w<=40)|cold,w),.4*z,0.)

def run():
    assert json.loads((V16/'choice.json').read_text())['index']==6
    for day in (14,13):
        rows,p,ix=selection(day)
        w=np.diff(p)
        cold=cold_rows(load('train','cand')[ix],p,14)
        if day==14:
            z=np.load(V16.parent/'v13/holdout/base14.npy')
            session=np.load(V16.parent/'v14/net_delta14.npy')
            x15=np.load(V15/'response_14.npy',mmap_mode='r')
            x16=np.load(V16/'response_14.npy',mmap_mode='r')
        else:
            z=np.load(V21/'base13.npy')
            torch.set_float32_matmul_precision('high')
            session=session_predict([session_model(s) for s in (1427,9137)],cached(14))
            torch.set_float32_matmul_precision('highest')
            x15=cached(15)
            x16=cached(16)
        z+=.25*session
        z+=curve(x15,w,cold,ix)
        z+=paired(x16,w,cold)
        if day==14:
            from scripts.benchmark_v17 import baseline
            np.testing.assert_array_equal(z,baseline(day)[5])
        result=metrics(p,load('train','labels')[ix],z).mean(0)
        print('Verified',day,len(w),'majority new',cold.sum(),'metrics',result,flush=True)
        if day==13:np.save(V21/'offset.npy',z)
if __name__=='__main__':run()
