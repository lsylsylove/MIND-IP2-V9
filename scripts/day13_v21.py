"""Build a time-disjoint ranking offset for learning on day 13."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.neural_v8 import ROOT,OUT,Data,Correction,load,digest,predict
from scripts.tree_v8 import data,TreeScorer
from scripts.metrics_v10 import metrics
V21=ROOT.parent/'v21'
CACHE=Path('/opt/mind-ip2-storage/cache_v21')

def selection(day):
    ctx,p=load('train','ctx'),load('train','ptr')
    w=np.diff(p)
    rows=np.flatnonzero((ctx[:,2]//86400==day)&(w>2))
    q=np.r_[0,w[rows].cumsum()]
    pos=np.repeat(p[rows]-q[:-1],w[rows])+np.arange(q[-1])
    return rows,q,pos

def base():
    import lightgbm as lgb
    torch.set_float32_matmul_precision('high')
    early=np.load(ROOT/'early.npy',mmap_mode='r')
    v7=ROOT.parent/'v7_return_calibration/learned/model.txt'
    v8=OUT/'trees12/model.txt'
    net=OUT/'temporal12/best.pth'
    cfg=json.loads((OUT/'temporal12/config.json').read_text())
    assert cfg['until']==12 and cfg['source']==digest(ROOT/'early.npy')
    assert json.loads((OUT/'trees12/config.json').read_text())['until']==12
    models=[lgb.Booster(model_file=str(f)) for f in [v7,v8]]
    assert all(m.num_trees()==75 for m in models)
    rows,q,pos=selection(13)
    print('Temporal data',len(rows),len(pos),flush=True)
    path=V21/'neural.npy'
    if not path.exists():
        state=torch.load(net,map_location='cuda',weights_only=True)
        model=Correction(state['mean'],torch.ones_like(state['mean']),cfg['dropout']).cuda()
        model.load_state_dict(state)
        d=Data('train',rows,early)
        np.testing.assert_array_equal(d.pos,pos)
        neural=predict(model,d)
        np.save(path,neural)
        del model,d
        torch.cuda.empty_cache()
    else:neural=np.load(path)
    from scripts.audit_return_calibration import construct,DATA
    a=data('train')
    prev=np.load(DATA/'transitions/previous.npy',mmap_mode='r')[:len(a.ctx)]
    off=np.load(DATA/'transitions/offsets.npy',mmap_mode='r')[:len(a.ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy',mmap_mode='r')[:off[-1]]
    # V7 used the original float32 table. Only V8 used a half-precision cache.
    exact=construct(a.ctx,a.ptr,a.ids,prev,off,prob,early)
    np.testing.assert_array_equal(exact[::131].astype('f2'),a.extras['calibrated'][::131])
    print('Verified calibration cache rounding',flush=True)
    scorers=[]
    def trees(indices,owners):
        blocks=[]
        for i in range(0,len(indices),240000):
            sl=slice(i,i+240000)
            x,names=a.take(indices[sl],owners[sl])
            if not scorers:scorers.extend(TreeScorer([m],names) for m in models)
            result=[None,None]
            for k in (1,0):
                if k==0:
                    col=names.index('calibrated_0')
                    x[:,col:col+16]=exact[indices[sl]]
                result[k]=scorers[k](x)[0]
                if i==0:
                    m=models[k]
                    src=x[:5000][:,[names.index(col) for col in m.feature_name()]]
                    np.testing.assert_array_equal(result[k][:5000],m.predict(src,raw_score=True,num_threads=4).astype('f'))
            blocks.append(np.stack(result))
            if i%2400000==0:print('Scored',i+len(x),flush=True)
        return np.concatenate(blocks,axis=1)
    # Independent parity with the previously frozen day-14 tree outputs.
    r14,q14,i14=selection(14)
    test=trees(i14[:50000],np.repeat(r14,np.diff(q14))[:50000])
    for k,f in enumerate((v7.parent/'train_delta.npy',v8.parent/'delta.npy')):
        np.testing.assert_array_equal(test[k],np.load(f,mmap_mode='r')[:50000])
    del r14,q14,i14
    print('Tree parity OK',flush=True)
    x=trees(pos,np.repeat(rows,np.diff(q)))
    z=early[pos]+(.25*x[0]+(.8/.7)*(.25*neural+.5*x[1]))
    path=V21/'base13.npy'
    np.save(path,z)
    info=dict(cutoff=12,day=13,n=len(rows),scores=metrics(q,load('train','labels')[pos],z).mean(0).tolist(),
              sha={str(f):digest(f) for f in (v7,v8,net,path,Path(__file__))})
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)

if __name__=='__main__':base()
