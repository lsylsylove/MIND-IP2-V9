"""Replay both correction models on dev and test, enforcing candidate alignment."""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.neural_v8 import OUT,ROOT,Data,Correction,predict,load,digest
from scripts.score_calibration_v7 import BASE,get_scores
from scripts.tree_v8 import predict as tree_predict
from scripts.residual_tree import FeatureSet,extra_features

def priors(split):
    cfg=json.loads((BASE/'selection.json').read_text())
    base=sum(w*get_scores(k,split,cfg['models'][k]) for k,w in cfg['base'].items())
    ext=str(ROOT.parent/'fusion_revisit_v6')
    return base,.6*base+.4*get_scores(ext,split,cfg['models'][ext])

def loaded_net():
    cfg=json.loads((OUT/'full14/config.json').read_text())
    state=torch.load(OUT/'full14/best.pth',map_location='cuda',weights_only=True)
    net=Correction(state['mean'],torch.ones_like(state['mean']),cfg['dropout']).cuda()
    net.load_state_dict(state)
    return net.eval()

def run(split):
    import lightgbm as lgb
    torch.set_float32_matmul_precision('high')
    base,_=priors(split)
    w=np.diff(load(split,'ptr'))
    rows=np.flatnonzero(w>2)
    net=loaded_net()
    dest=OUT/f'pred_{split}.npy'
    assert not dest.exists()
    total=int(w[rows].sum())
    results=np.empty((2,total),np.float32)
    offset=0
    for i in range(0,len(rows),400000):
        r=rows[i:i+400000]
        data=Data(split,r,base)
        z=predict(net,data)
        results[0,offset:offset+len(z)]=z
        offset+=len(z)
        print(split,'neural',offset,'of',total,flush=True)
        del data
    if offset!=total:raise ValueError('Partial prediction')
    if split=='test':np.testing.assert_array_equal(results[0],np.load(OUT/'full14/delta.npy'))
    del net
    torch.cuda.empty_cache()
    extras=extra_features(split,dict(revisit=True,omission=True))
    for k in ('calibrated','evidence'):
        extras[k]=np.load(OUT/'features'/f'{k}_{split}.npy',mmap_mode='r')
    data=FeatureSet(split,base,extras=extras,robust=True)
    model=lgb.Booster(model_file=str(OUT/'trees14/model.txt'))
    results[1]=tree_predict(data,model,False)
    if split=='test':np.testing.assert_array_equal(results[1],np.load(OUT/'trees14/delta.npy'))
    assert np.isfinite(results).all()
    np.save(dest,results)
    report=dict(split=split,sha256=digest(dest),candidates=total,
                weights={k:digest(OUT/k) for k in ['full14/best.pth','trees14/model.txt','full14/config.json','trees14/config.json']},
                code={k:digest(Path(k)) for k in ['scripts/predict_v8.py','scripts/neural_v8.py','scripts/tree_v8.py','scripts/build_v8.py','src/return_evidence.cpp','scripts/score_calibration_v7.py']})
    dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('Finished',split,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
