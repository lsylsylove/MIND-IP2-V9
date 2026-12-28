"""Replay selected reader models, verify the submission-format dev, then stage a local ZIP."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v11 import V10,V11,SELECTED,SEEDS,CACHE,load,digest,adjustment
from scripts.train_v11 import restore,inputs,infer
from scripts.predict_v10 import indices
from scripts.select_v10 import cold_rows
from scripts.export_v6 import DATA,OUT,check_dev,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect
from scripts.audit_v10 import top
from scripts.compare_transfer import change
from scripts.metrics_v10 import metrics

def pipeline():
    paths=[Path(f'scripts/{k}_v11.py') for k in ('collaborative','build','bench','train','select','export')]
    paths.extend(Path(k) for k in ('scripts/reader_response_v9.py','src/reader_response.cpp','scripts/select_v10.py',
                 'scripts/predict_v10.py','scripts/train_v10.py','src/rank_writer.py','src/submission.py'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()

def choose():
    t,d=[json.loads((V11/f'grid_{day}.json').read_text()) for day in (14,15)]
    assert len(t)==len(d)==20
    choices=[]
    for a,b in zip(t,d):
        assert a['normal']==b['normal'] and a['novel']==b['novel']
        if all(min(m['gains']+[m['ci95'][0],m['cold'],m['wide'],m['late']])>0 for m in (a,b)):
            choices.append(dict(**b,day14=a))
    peak=max(r['delta'] for r in choices)
    return max((r for r in choices if r['delta']>=peak-.000002),key=lambda r:r['day14']['delta'])

def select():
    best=choose()
    files=[V10/'selection.json',V11/'grid_14.json',V11/'grid_15.json',V11/'spectral.npz',V11/'spectral.json',CACHE/'collab_15.npy']
    files += [V10/t/k for t in ['recheck','official_test'] for k in ['scores.npy','report.json']]
    files += [V11/f'net{s}'/k for s in SEEDS for k in ['best.pth','config.json','dev.npy','late.npy']]
    cfg=dict(**best,pipeline_sha256=pipeline(),locked={str(p):digest(p) for p in files})
    SELECTED.mkdir(exist_ok=False)
    (SELECTED/'selection.json').write_text(json.dumps(cfg,indent=2))
    print('Selected',best['normal'],best['novel'],best['auc'],best['day14']['auc'],flush=True)

def replay(split,cfg):
    import torch
    torch.cuda.set_per_process_memory_fraction(.11)
    torch.set_float32_matmul_precision('highest')
    tag='recheck' if split=='test' else split
    ctx,p,c=[load(split,k) for k in ('ctx','ptr','cand')]
    w=np.diff(p)
    cold=cold_rows(c,p,15)
    old=np.load(V10/tag/'scores.npy',mmap_mode='r')
    new=old.copy()
    nets=[restore(seed) for seed in SEEDS]
    count=0
    days=ctx[:,2]//86400
    for day in np.unique(days):
        rows=np.flatnonzero((w>2)&(days==day))
        idx=indices(p,rows)
        x=inputs(day,w[rows],ctx[rows,3])
        preds=[infer(net,x) for net in nets]
        if split=='test':
            for seed,z in zip(SEEDS,preds):
                np.testing.assert_array_equal(z,np.load(V11/f'net{seed}/dev.npy'))
        delta=adjustment(sum(preds)/len(nets),np.repeat(cold[rows],w[rows]),cfg['normal'],cfg['novel'])
        new[idx]+=delta
        count+=len(idx)
        print('Replayed',day,len(rows),len(idx),count,flush=True)
        del x,idx,preds
    excluded=np.repeat(w<=2,w)
    assert count==(~excluded).sum() and len(new)==len(c) and np.isfinite(new).all()
    np.testing.assert_array_equal(old[excluded],new[excluded])
    diff=top(p,old)!=top(p,new)
    if split=='test':
        y=load(split,'labels')
        d=metrics(p,y,new)[:,0]-metrics(p,y,old)[:,0]
    groups=[('all',w>0),('cold_larger',cold&(w>2)),('warm_larger',(~cold)&(w>2)),('pairs',w==2)]
    groups.extend((f'day_{day}',days==day) for day in np.unique(days))
    audit={}
    for key,keep in groups:
        a=dict(rows=int(keep.sum()),changed=float(diff[keep].mean()))
        if split=='test':a.update(**change(ctx[keep,1],d[keep]))
        audit[key]=a
    print(audit,flush=True)
    return new,audit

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
    origin=json.loads((V10/tag/'report.json').read_text())
    assert origin['selection_sha256']==digest(V10/'selection.json')
    scores,audit=replay(split,cfg)
    src=DATA/split/'behaviors.tsv'
    models=origin['models'].copy()
    for seed in SEEDS:
        parent=V11/f'net{seed}'
        models[str(parent)]=dict(weight=1/len(SEEDS),checkpoint_sha256=digest(parent/'best.pth'),config_sha256=digest(parent/'config.json'))
    report=dict(split=split,impressions=audit['all']['rows'],candidates=len(scores),selection_sha256=sig,
                pipeline_sha256=pipeline(),models=models,pair_route=origin['pair_route'],behavior_sha256=digest(src),
                spectral_sha256=digest(V11/'spectral.npz'),official_score=None,normal=cfg['normal'],novel=cfg['novel'],
                parent_selection=origin['selection_sha256'])
    assert report['behavior_sha256']==origin['behavior_sha256']
    if not dev:assert (report['behavior_sha256'],report['impressions'],len(scores))==MIND_TEST
    dest=SELECTED/tag
    dest.mkdir(exist_ok=False)
    np.save(dest/'scores.npy',scores)
    (dest/'transfer_v11.json').write_text(json.dumps(audit,indent=2))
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
        stage(SELECTED/'recheck',dest,Path('output/v11'))
        inspect(Path('output/v11/prediction.zip'))

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1] in ('test','official_test'):export(sys.argv[1])
    else:raise ValueError(sys.argv[1])
