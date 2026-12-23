"""Batch GPU evaluation of the two chronological calibration trees."""
import sys,json,ctypes
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_calibration_v7 import OUT as FIRST
from scripts.audit_return_calibration import construct,corpus,DATA,ROOT,load
from scripts.residual_tree import FeatureSet,extra_features,FEATURES
from scripts.fast_tree import TreeScorer
from scripts.export_v6 import get_scores,digest

BASE=ROOT.parent/'v6_selected'
RUNS=[FIRST,FIRST.parent/'learned14']


def features(split):
    cfg=json.loads((ROOT/'early.json').read_text())
    assert cfg['last_day']==11 and not cfg['ip2'] and cfg['sha256']==digest(ROOT/'early.npy')
    assert cfg['checkpoint_sha256']==digest(Path(cfg['run'])/'best.pth')
    sel=json.loads((BASE/'selection.json').read_text())
    def score(s):
        return sum(w*get_scores(k,s,sel['models'][k]) for k,w in sel['base'].items())
    splits=['train','test']+(['official_test'] if split=='official_test' else [])
    logits=[np.load(ROOT/'early.npy')]+[score(s) for s in splits[1:]]
    ctx,p,c=corpus(splits)
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    print('Calibrating',split,len(c),flush=True)
    evidence=construct(ctx,p,c,prev,off,prob,np.concatenate(logits))[-len(logits[-1]):].copy()
    if not np.isfinite(evidence).all():raise ValueError('Invalid evidence')
    extras=extra_features(split,dict(revisit=True,omission=True))
    return FeatureSet(split,logits[-1],extras={**extras,'calibrated':evidence},robust=True)


def block(data,lo,hi):
    p=data.ptr
    start,stop=int(p[lo]),int(p[hi])
    widths=data.width[lo:hi]
    keep=np.repeat(widths>2,widths)
    r=np.repeat(np.arange(lo,hi),widths)
    ctx=data.ctx[r]
    raw=data.logits[start:stop]
    centered=raw-data.avg[r]
    columns=[data.width[r],ctx[:,3],ctx[:,2]%86400,centered,centered/data.scale[r],raw-data.peak[r],data.scale[r]]
    chunks=[torch.from_numpy(np.stack(columns,1,dtype=np.float32)).cuda()]
    def tensor(a):
        return torch.from_numpy(np.array(a[start:stop],copy=True,order='C')).cuda().float()
    for k,which in FEATURES.items():
        a=tensor(data.arr[k])
        chunks.append(a.index_select(1,torch.as_tensor(which,device='cuda')))
    chunks.extend(tensor(x) for x in data.extras.values())
    matrix=torch.cat(chunks,1)[torch.from_numpy(keep).cuda()].T.contiguous()
    if not torch.isfinite(matrix).all().item(): raise ValueError('Invalid matrix')
    return matrix


def trees(scorer,x):
    n=x.shape[1]
    assert x.is_contiguous() and x.dtype==torch.float32 and x.shape[0]==len(scorer.columns)
    result=torch.empty((len(scorer.models),n),device='cuda',dtype=torch.float32)
    for dst,(nodes,roots,leaves) in zip(result,scorer.models):
        status=scorer.fn(nodes.data_ptr(),roots.data_ptr(),leaves.data_ptr(),len(roots),x.data_ptr(),n,
                         dst.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(status)
    return result.cpu().numpy()


def run(split,dest):
    import lightgbm as lgb
    data=features(split)
    models=[lgb.Booster(model_file=str(run/'model.txt')) for run in RUNS]
    w=data.width
    ix=np.flatnonzero(np.repeat(w>2,w))[:10000]
    x,names=data.take(ix,np.searchsorted(data.ptr,ix,side='right')-1)
    scorer=TreeScorer(models,names)
    arr=np.empty((len(models),int(w[w>2].sum())),np.float32)
    offset=0
    for lo in range(0,len(w),15000):
        mat=block(data,lo,min(lo+15000,len(w)))
        if not lo:
            np.testing.assert_array_equal(mat[:,:len(ix)].cpu().numpy().T,x)
        preds=trees(scorer,mat)
        if not lo:
            np.testing.assert_array_equal(preds[:,:len(ix)],scorer(x))
        arr[:,offset:offset+preds.shape[1]]=preds
        offset+=preds.shape[1]
        del mat
        if lo%150000==0: print(split,offset,arr.shape[1],flush=True)
    if offset!=arr.shape[1] or not np.isfinite(arr).all(): raise ValueError('Invalid coverage')
    if split=='test':
        for a,run in zip(arr,RUNS):
            np.testing.assert_array_equal(a,np.load(run/'test_delta.npy'))
    np.save(dest,arr)
    record=dict(split=split,sha256=digest(dest),models={str(k):digest(k/'model.txt') for k in RUNS},
                code={k:digest(Path(k)) for k in ['scripts/score_calibration_v7.py','scripts/audit_return_calibration.py',
                      'src/return_calibration.cpp','scripts/fit_calibration_v7.py','scripts/fast_tree.py','src/tree_score.cu']},
                selection=digest(BASE/'selection.json'),prior=digest(ROOT/'structural/pred.npy'),
                early=digest(ROOT/'early.npy'))
    dest.with_suffix('.json').write_text(json.dumps(record,indent=2))
    print('Checked',split,arr.shape,flush=True)

if __name__=='__main__':
    for s in ['test','official_test']:
        dest=FIRST.parent/f'calibration_{s}.npy'
        if dest.exists():raise FileExistsError(dest)
        run(s,dest)
