"""Reconstruct a frozen history-aware ranker and validate all exported rows locally."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v12 import V11,V12,V9,SELECTED,adjust,personal,choose,correction,histories,load,digest,cold_rows
from scripts.predict_v10 import indices
from scripts.export_v6 import DATA,OUT,check_dev,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect
from scripts.audit_v10 import top

def pipeline():
    paths=[Path(f'scripts/{k}_v12.py') for k in ('history','replay_history','temporal','feedback','fit','select','export')]
    paths.extend(Path(k) for k in ('scripts/reader_response_v9.py','src/reader_response.cpp','scripts/select_v10.py',
                 'scripts/predict_v10.py','scripts/fit_v9.py','scripts/collaborative_v11.py','src/rank_writer.py','src/submission.py'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()

def select():
    best=choose()
    files=[V11/'selection.json',V9/'feedback.json',V12/'linear.json',V12/'coverage.json',
           V12/'people_14.json',V12/'people_14.npy',V12/'updated_history_delta.npy']
    files.extend(V12/f'choices_{d}.json' for d in (14,15))
    files.extend(V12/f'personal_{d}.npy' for d in range(14,23))
    files.extend(V9/f'known_{s}.npy' for s in ('test','official_test'))
    files.extend(V11/t/k for t in ['recheck','official_test'] for k in ['scores.npy','report.json'])
    cfg=dict(**best,pipeline_sha256=pipeline(),locked={str(p):digest(p) for p in files})
    SELECTED.mkdir(exist_ok=False)
    (SELECTED/'selection.json').write_text(json.dumps(cfg,indent=2))
    print('Selected',best['personal'],best['normal'],best['novel'],best['auc'],best['proxy']['auc'],flush=True)

def score(split,cfg):
    dev=split=='test'
    folder='recheck' if dev else split
    params=json.loads((V12/'linear.json').read_text())
    assert params['baseline']==digest(V11/'selection.json') and params['code']==digest(Path('scripts/fit_v12.py'))
    old=np.load(V11/folder/'scores.npy',mmap_mode='r')
    ctx,p,c=[load(split,k) for k in ('ctx','ptr','cand')]
    w=np.diff(p)
    known=personal(split)
    cold=cold_rows(c,p,15)
    _,cnt,coverage=histories(split,14)
    scores=old.copy()
    if dev:
        from scripts.replay_history_v12 import refresh
        _,expected=refresh()
        np.testing.assert_array_equal(cnt,expected)
        delta=np.load(V12/'updated_history_delta.npy')
        if delta.shape!=scores.shape or delta[np.repeat(cnt==0,w)].any():raise ValueError('Inconsistent history refresh')
        scores+=delta
    else:
        if cnt.any() or coverage!=json.loads((V12/'coverage.json').read_text()):raise ValueError('Recompute history scores for this input')
    print('History coverage',coverage,flush=True)
    total=0
    for day in np.unique(ctx[:,2]//86400):
        rows=np.flatnonzero((w>2)&(ctx[:,2]//86400==day))
        ix=indices(p,rows)
        x=correction(day,params)
        scores[ix]=adjust(scores[ix],cfg['personal'],known[ix],x,np.repeat(cold[rows],w[rows]),cfg['normal'],cfg['novel'])
        total+=len(ix)
        print(day,len(rows),len(x),flush=True)
    excluded=np.repeat(w<=2,w)
    assert np.isfinite(scores).all() and total==(~excluded).sum() and len(scores)==len(c)
    np.testing.assert_array_equal(scores[excluded],old[excluded])
    changed=top(p,scores)!=top(p,old)
    return scores,dict(coverage=coverage,top1_changed=float(changed.mean()),pair_changes=int(changed[w==2].sum()),
                       majority_unseen=int((cold&(w>2)).sum()),candidates=len(scores),rows=len(ctx))

def export(split):
    dev=split=='test'
    tag='recheck' if dev else split
    cfg=json.loads((SELECTED/'selection.json').read_text())
    sig=digest(SELECTED/'selection.json')
    assert cfg['pipeline_sha256']==pipeline()
    for k,v in cfg['locked'].items():assert digest(Path(k))==v,k
    if not dev:
        val=json.loads((SELECTED/'recheck/report.json').read_text())
        check_dev(val,cfg)
        assert sig==val['selection_sha256']
    origin=json.loads((V11/tag/'report.json').read_text())
    assert origin['selection_sha256']==digest(V11/'selection.json')
    scores,audit=score(split,cfg)
    src=DATA/split/'behaviors.tsv'
    models=origin['models'].copy()
    key=str(V9/'feedback')
    assert models[key]['weight']==1 and models[key]['checkpoint_sha256']==digest(V9/'feedback.json')
    models[key]['weight']=cfg['personal']
    models[str(V12/'linear')]=dict(weight=cfg['normal'],novel=cfg['novel'],checkpoint_sha256=digest(V12/'linear.json'),
                                  config_sha256=digest(V12/'people_14.json'))
    report=dict(split=split,impressions=audit['rows'],candidates=len(scores),selection_sha256=sig,
                pipeline_sha256=pipeline(),models=models,pair_route=origin['pair_route'],behavior_sha256=digest(src),
                official_score=None,audit=audit,parent_selection=origin['selection_sha256'])
    assert report['behavior_sha256']==origin['behavior_sha256']
    if not dev:assert (report['behavior_sha256'],report['impressions'],len(scores))==MIND_TEST
    dest=SELECTED/tag
    dest.mkdir(exist_ok=False)
    np.save(dest/'scores.npy',scores)
    print('Ranking',audit,flush=True)
    txt=dest/'prediction.txt'
    write_hidden_ranks(OUT/split,src,scores,txt,workers=6,labeled=dev)
    report['prediction_sha256']=digest(txt)
    if dev:
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,cfg)
        for k in ('auc','mrr','ndcg5','ndcg10'):assert report['dev'][k]>origin['dev'][k]
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
        assert report['submission_sha256']!=origin['submission_sha256']
    assert cfg['pipeline_sha256']==pipeline() and sig==digest(SELECTED/'selection.json')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if not dev:
        stage(SELECTED/'recheck',dest,Path('output/v12'))
        inspect(Path('output/v12/prediction.zip'))

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1] in ('test','official_test'):export(sys.argv[1])
    else:raise ValueError(sys.argv[1])
