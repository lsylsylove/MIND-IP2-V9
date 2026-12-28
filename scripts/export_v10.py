"""Freeze the transfer-checked V10 choice, validate all ranks and stage locally."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v10 import V9,V10,SELECTED,load,digest,cold_rows,correction
from scripts.export_v6 import DATA,OUT,check_dev,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect

def pipeline():
    h=hashlib.sha256()
    for name in ['scripts/export_v10.py','scripts/select_v10.py','scripts/predict_v10.py','scripts/train_v10.py',
                 'scripts/gated_v10.py','scripts/bench_v10.py','scripts/build_v10.py','scripts/metrics_v10.py',
                 'src/metrics_v10.cpp','src/slate_feedback.cpp','src/rank_writer.py','src/submission.py']:
        h.update(Path(name).read_bytes())
    return h.hexdigest()

def select():
    choices=[]
    a,b=[json.loads((V10/f'selection_{day}.json').read_text()) for day in (14,15)]
    assert len(a)==len(b)==21
    for t,r in zip(a,b):
        assert all(r[k]==t[k] for k in ('gate','conditional','direct'))
        if all(min(m['ranking_gains']+[m['ci95'][0],m['cold'],m['wide'],m['late']])>0 for m in [r,t]):
            choices.append(dict(**r,day14=t))
    # Prioritize time-separated transfer among statistically close dev scores.
    peak=max(m['delta'] for m in choices)
    best=max((m for m in choices if m['delta']>=peak-.00002),key=lambda r:r['day14']['delta'])
    v9=json.loads(Path('output/v9/official_score.json').read_text())
    assert v9['submission_sha256']==digest(Path('output/v9/prediction.zip'))
    files=[V9/'selection.json',V9/'recheck/scores.npy',V9/'official_test/scores.npy',V10/'selection_14.json',
           V10/'selection_15.json',V10/'replayed_test.json']
    cfg=dict(**best,pipeline_sha256=pipeline(),locked={str(p):digest(p) for p in files})
    SELECTED.mkdir(exist_ok=False)
    (SELECTED/'selection.json').write_text(json.dumps(cfg,indent=2))
    print('Selected',cfg['gate'],cfg['direct'],cfg['conditional'],cfg['auc'],cfg['day14']['delta'],flush=True)

def export(split):
    dev=split=='test'
    tag='recheck' if dev else 'official_test'
    cfg=json.loads((SELECTED/'selection.json').read_text())
    sig=digest(SELECTED/'selection.json')
    assert cfg['pipeline_sha256']==pipeline()
    for k,v in cfg['locked'].items():assert digest(Path(k))==v,k
    if not dev:
        val=json.loads((SELECTED/'recheck/report.json').read_text())
        check_dev(val,cfg)
        assert sig==val['selection_sha256']
    path=V10/f'replayed_{split}.npy'
    manifest=json.loads(path.with_suffix('.json').read_text())
    ref=json.loads((V10/'replayed_test.json').read_text())
    assert manifest['split']==split and digest(path)==manifest['sha256']
    assert manifest['weights']==ref['weights'] and manifest['code']==ref['code']
    for k,v in manifest['code'].items():assert digest(Path(k))==v
    for k,v in manifest['weights'].items():assert digest(V10/k)==v
    origin=json.loads((V9/tag/'report.json').read_text())
    assert origin['selection_sha256']==digest(V9/'selection.json')
    base=np.load(V9/tag/'scores.npy',mmap_mode='r')
    ptr,c=load(split,'ptr'),load(split,'cand')
    w=np.diff(ptr)
    cold=cold_rows(c,ptr,15)
    use=np.repeat(w>2,w)
    assert use.sum()==manifest['n']
    cond,gate,direct=np.load(path,mmap_mode='r')
    delta=correction(gate,direct,cond,np.repeat(cold,w),cfg)
    scores=base.copy()
    scores[use]+=delta[use]
    assert np.isfinite(scores).all() and len(scores)==ptr[-1]
    np.testing.assert_array_equal(scores[~use],base[~use])
    src=DATA/split/'behaviors.tsv'
    models=origin['models'].copy()
    for key,name in [('conditional','conditional'),('gate','gated')]:
        if cfg[key]:
            models[str(V10/name)]=dict(weight=cfg[key],checkpoint_sha256=digest(V10/name/'best.pth'),
                    config_sha256=digest(V10/name/'config.json'),majority_unseen_only=key=='conditional')
    report=dict(split=split,impressions=len(w),candidates=len(scores),selection_sha256=sig,
                pipeline_sha256=pipeline(),models=models,pair_route=origin['pair_route'],
                direct=cfg['direct'],feedback_sha256=manifest['sha256'],behavior_sha256=digest(src),
                majority_unseen_nonpair=int((cold&(w>2)).sum()),official_score=None)
    assert report['behavior_sha256']==origin['behavior_sha256']
    if not dev:assert (report['behavior_sha256'],len(w),len(scores))==MIND_TEST
    dest=SELECTED/tag
    dest.mkdir(exist_ok=False)
    np.save(dest/'scores.npy',scores)
    txt=dest/'prediction.txt'
    print('Checking',split,len(w),len(scores),report['majority_unseen_nonpair'],flush=True)
    write_hidden_ranks(OUT/split,src,scores,txt,workers=6,labeled=dev)
    report['prediction_sha256']=digest(txt)
    if dev:
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,cfg)
        for k in ['auc','mrr','ndcg5','ndcg10']:assert report['dev'][k]>origin['dev'][k]
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
        assert report['submission_sha256']!=origin['submission_sha256']
    assert cfg['pipeline_sha256']==pipeline() and sig==digest(SELECTED/'selection.json')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if not dev:
        stage(SELECTED/'recheck',dest,Path('output/v10'))
        inspect(Path('output/v10/prediction.zip'))

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1] in ('test','official_test'):export(sys.argv[1])
    else:raise ValueError(sys.argv[1])
