"""Choose weights on labeled dev. Tree corrections are relative to the frozen V5 logits."""
from pathlib import Path
import json,argparse,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.score_v6 import Dev
from scripts.residual_tree import ROOT,OUT,load
from scripts.stage_submission import digest


def apply_pair(scores,pair):
    ix=pair['score']!=0
    pos=pair['pos'][ix]
    scores[pos[:,0]]=pair['score'][ix]
    scores[pos[:,1]]=-pair['score'][ix]


def options():
    # Restrict the grid to a small set with out-of-time evidence.
    for name in ('omission12','omission14','estimated12','estimated14'):
        for alpha in (.50,.75,1.):
            yield 0.,{name:alpha}
    for mix in [dict(omission12=.5,omission14=.5),dict(omission12=.5,estimated14=.5),
                dict(omission12=.4,omission14=.3,estimated14=.3)]:
        for fraction,alpha in [(0,.65),(0,.8),(.2,.65),(.2,.8),(.4,.55),(.4,.7),(.6,.4)]:
            yield fraction,{k:v*alpha for k,v in mix.items()}


def select(out):
    neural=OUT.parent/'fusion_revisit_v6'
    if neural.with_suffix('.exit').read_text().strip()!='0':
        raise ValueError('Neural training is not finished')
    dev=Dev()
    x=np.load(neural/'dev.npy')
    with np.load(ROOT/'pair_test.npz') as pairs:
        assert np.array_equal(pairs['pos'][pairs['raw']!=0],dev.pair)
        assert np.array_equal(np.sign(pairs['raw'][pairs['raw']!=0]),np.sign(dev.margin))
        active=pairs['score']!=0
        dev.pair=pairs['pos'][active]
        dev.margin=pairs['score'][active]
    stats=[dict(fraction=0.,trees={},**dev.compare(dev.base))]
    print('Pair-only change',stats[0],flush=True)
    delta={}
    for fraction,weights in options():
        score=(1-fraction)*dev.base+fraction*x
        adjust=np.zeros(dev.nonpair.sum(),np.float32)
        for name,w in weights.items():
            if name not in delta:
                delta[name]=np.load(ROOT/name/'dev_delta.npy')
            adjust+=w*delta[name]
        score[dev.nonpair]+=adjust
        row=dict(fraction=fraction,trees=weights,**dev.compare(score))
        stats.append(row)
        print(fraction,weights,*[round(row[k],7) for k in ['auc','mrr','late_delta','empty_delta','cold_delta']],flush=True)
    valid=[r for r in stats if r['late_delta']>0 and r['cold_delta']>0 and r['early_delta']>0 and r['empty_delta']>0
           and r['auc']>.791 and r['mrr']>.43496 and r['ndcg5']>.48116 and r['ndcg10']>.53358]
    winner=max(valid,key=lambda r:r['auc'])
    print('Selected',winner,flush=True)
    out.mkdir(exist_ok=False,parents=True)
    (out/'grid.json').write_text(json.dumps(stats,indent=2))
    models={}
    base=json.loads((OUT.parent/'v5_selected/blend.json').read_text())
    for k,w in [*base.items(),(str(neural),winner['fraction'])]:
        if w==0:
            continue
        run=Path(k)
        models[k]=dict(weight=w if run==neural else (1-winner['fraction'])*w,
                       checkpoint_sha256=digest(run/'best.pth'),config_sha256=digest(run/'config.json'),
                       dev_sha256=digest(run/'dev.npy'))
    for name,w in winner['trees'].items():
        run=ROOT/name
        models[str(run)]=dict(weight=w,checkpoint_sha256=digest(run/'model.txt'),
                               config_sha256=digest(run/'run.json'),dev_sha256=digest(run/'dev_delta.npy'))
    if any(k.startswith('estimated') for k in winner['trees']):
        models[str(ROOT/'structural')]=dict(weight=1,checkpoint_sha256=digest(ROOT/'structural/model.txt'),
                                           config_sha256=digest(ROOT/'structural/report.json'))
    (out/'selection.json').write_text(json.dumps(dict(**winner,base=base,models=models),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT.parent/'v6_selected')
    select(**vars(p.parse_args()))
