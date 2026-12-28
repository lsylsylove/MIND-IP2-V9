"""Separate reported progress from history refresh and the approximate day-14 control."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bridge_v26 import refresh,V22,R,load,get,change,metrics,cold_rows,groups
from scripts.compare_v28 import baseline as v27_baseline
from scripts.retention_v34 import V34
from scripts.stage_submission import digest

def baseline(day):
    # Rebuild the frozen V34 day-14 reference from the V27 long-list scores.
    assert day == 14
    ctx, ptr, labels, width, cold, scores, late = v27_baseline(day)
    delta = .45 * np.load(
        V34 / 'pred_14.npy', mmap_mode='r')[:, 0]

    scores[np.repeat(width > 2, width)] += delta
    late += delta[np.repeat(ctx[:, 2] % 86400 >= 17 * 3600, width)]
    return ctx, ptr, labels, width, cold, scores, late


def audit():
    official={}
    for v in [9,12,34]:
        root=Path(f'output/v{v}')
        receipt=json.loads((root/'official_score.json').read_text())
        assert receipt['source']=='user_report'
        assert receipt['submission_sha256']==digest(root/'prediction.zip')
        official[str(v)]=receipt
    gap=.8-official['34']['auc']
    out={'reported':official,'gap':gap,'dev':{}}
    p,y,ctx=[load('test',k) for k in ('ptr','labels','ctx')]
    now=metrics(p,y,get(34))
    for k,z in [('V9',get(9)),('V9_refreshed',get(9)+np.load(R/'v12/updated_history_delta.npy')),
                ('V12',get(12)),('V31',get(31))]:
        m=metrics(p,y,z)
        out['dev'][k]=dict(reference=m.mean(0).tolist(),gain=(now-m).mean(0).tolist())
        print('V34 dev gain over',k,(now-m).mean(0),flush=True)
    ctx,p,y,w,cold,z,_=baseline(14)
    _,known,prior=np.load(V22/'fixed_14.npy',mmap_mode='r').T
    v9=refresh(np.load(R/'v13/holdout/base14.npy')+prior+known)
    tc,tp,ta=[load('official_test',k) for k in ('ctx','ptr','cand')]
    tw=np.diff(tp)
    target=cold_rows(ta,tp,15)&(tw>2)
    test=np.bincount(groups(tw[target],tc[target]),minlength=120)
    g=groups(w[cold],ctx[cold])
    counts=np.bincount(g,minlength=120)
    wt=(test/np.maximum(counts,1)*(counts>=100))[g]
    diff=metrics(p,y,z)-metrics(p,y,v9)
    out['training_proxy']={'covered':int(test[counts>=100].sum()),'target':int(test.sum()),
                           'weighted_gain':np.average(diff[cold],axis=0,weights=wt).tolist()}
    for k,mask in [('new',cold),('evening',cold&(ctx[:,2]%86400>=17*3600)),
                   ('short',cold&(w<=10)),('medium',cold&(w>10)&(w<=40)),('wide',cold&(w>40))]:
        out['training_proxy'][k]=change(ctx[mask,1],diff[mask,0])
    print('Day 14 proxy',out['training_proxy'],flush=True)
    print('Reported gain over V9',official['34']['auc']-official['9']['auc'],'gap to 0.8000',gap,flush=True)
    (R/'v34/official_comparison.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':audit()
