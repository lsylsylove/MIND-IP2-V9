"""Lock the dev choice, independently rescore it, and stage an offline submission."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_v9 import V9,V8,SELECTED,load,digest,SOURCE,combine,feedback,Benchmark,row_auc
from scripts.compare_transfer import change
from scripts.export_v6 import DATA,OUT,write_hidden_ranks,evaluate,pack_prediction,stage,MIND_TEST,check_dev,get_scores
from scripts.check_v8_submission import inspect

NET=V9/'fusion'

def signatures():
    h=hashlib.sha256()
    for name in ['scripts/export_v9.py','scripts/fit_v9.py','scripts/select_v9.py','scripts/profiles_v9.py',
                 'scripts/reader_response_v9.py','scripts/past_clicks_v9.py','scripts/fusion_v9.py','scripts/predict_v9.py',
                 'src/reader_response.cpp','src/past_clicks.cpp','src/slates.py','src/context_ranker.py',
                 'src/rank_writer.py','src/submission.py','scripts/train_context.py']:
        h.update(Path(name).read_bytes())
    return h.hexdigest()

def select():
    rows=json.loads((V9/'joint_grid.json').read_text())
    base=json.loads((V8/'selection.json').read_text())
    eligible=[r for r in rows if r['split']=='test' and min(r[k] for k in ['cold','late','empty','wide','small'])>0
              and all(r[k]>base[k] for k in ['auc','mrr','ndcg5','ndcg10']) and r['ci95'][0]>0]
    best=max(eligible,key=lambda x:x['auc'])
    assert best['amount']==.4
    coefs=json.loads((V9/'feedback.json').read_text())['coefs']
    b=Benchmark(True)
    z=combine(b.base,b.multi,np.load(V9/'response_train.npy',mmap_mode='r')[b.valid],
              feedback(np.load(V9/'known_train.npy',mmap_mode='r'),coefs),None,best['alpha'],best['beta'],0.)
    diff=row_auc(b.p,b.y,z)-b.old
    temporal={}
    for name,ix in [('late',b.late),('late_majority_unseen',b.late&b.cold)]:
        temporal[name]=dict(base=b.old[ix].mean(),**change(b.ctx[ix,1],diff[ix]))
        assert temporal[name]['ci95'][0]>0
    keys=[V8/'selection.json',V9/'feedback.json',V9/'basis.npy',V9/'joint_grid.json',
          NET/'best.pth',NET/'config.json',NET/'scale.pt',NET/'dev.npy',SOURCE/'dev.npy',
          V8/'recheck/scores.npy',V8/'official_test/scores.npy',V9/'known_test.npy',V9/'response_test.npy']
    assert digest(V8/'selection.json')==inspect(Path('output/v8/prediction.zip'))['selection_sha256']
    cfg=dict(**best,coefs=coefs,day14_without_neural_replacement=temporal,
             locked={str(k):digest(k) for k in keys},pipeline_sha256=signatures())
    print('Locked',best,temporal,flush=True)
    SELECTED.mkdir(exist_ok=False)
    (SELECTED/'selection.json').write_text(json.dumps(cfg,indent=2))


def export(split):
    dev=split=='test'
    tag='recheck' if dev else 'official_test'
    cfg=json.loads((SELECTED/'selection.json').read_text())
    sig=digest(SELECTED/'selection.json')
    assert cfg['pipeline_sha256']==signatures()
    for path,checksum in cfg['locked'].items():assert digest(Path(path))==checksum,path
    if not dev:
        val=json.loads((SELECTED/'recheck/report.json').read_text())
        check_dev(val,cfg)
        assert val['selection_sha256']==sig
        hashes=json.loads((NET/'replayed.json').read_text())
        for key in ['best.pth','scale.pt','config.json','dev.npy','official_test.npy']:
            assert digest(NET/key)==hashes[key]
    origin=json.loads((V8/tag/'report.json').read_text())
    assert origin['selection_sha256']==digest(V8/'selection.json')
    models=origin['models'].copy()
    v6=models.pop(str(SOURCE))
    assert v6['weight']==cfg['amount']
    old=get_scores(str(SOURCE),split,v6)
    if dev:np.testing.assert_array_equal(old,np.load(SOURCE/'dev.npy'))
    neural=NET/('dev.npy' if dev else 'official_test.npy')
    new=np.load(neural,mmap_mode='r')
    delta=new-old
    ref=np.load(V8/tag/'scores.npy',mmap_mode='r')
    w=np.diff(load(split,'ptr'))
    multi=np.repeat(w>2,w)
    profile,known=[V9/f'{name}_{split}.npy' for name in ('response','known')]
    scores=combine(ref,multi,np.load(profile,mmap_mode='r'),feedback(np.load(known,mmap_mode='r'),cfg['coefs']),
                   delta,cfg['alpha'],cfg['beta'],cfg['amount'])
    np.testing.assert_array_equal(scores[~multi],ref[~multi])
    models[str(NET)]=dict(weight=cfg['amount'],checkpoint_sha256=digest(NET/'best.pth'),
                          config_sha256=digest(NET/'config.json'),scale_sha256=digest(NET/'scale.pt'))
    models[str(V9/'feedback')]=dict(weight=cfg['beta'],checkpoint_sha256=digest(V9/'feedback.json'),
                                    config_sha256=sig)
    src=DATA/split/'behaviors.tsv'
    report=dict(split=split,selection_sha256=sig,pipeline_sha256=signatures(),models=models,pair_route=origin['pair_route'],
                impressions=len(w),candidates=len(scores),behavior_sha256=digest(src),official_score=None,
                personal_weight=cfg['alpha'],artifacts={str(k):digest(k) for k in (profile,known,neural)})
    if not dev and (report['behavior_sha256'],len(w),len(scores))!=MIND_TEST:raise ValueError('Wrong split')
    assert report['behavior_sha256']==origin['behavior_sha256']
    dest=SELECTED/tag
    dest.mkdir(exist_ok=False)
    np.save(dest/'scores.npy',scores)
    txt=dest/'prediction.txt'
    print('Validating ranks',split,len(scores),flush=True)
    write_hidden_ranks(OUT/split,src,scores,txt,workers=8,labeled=dev)
    report['prediction_sha256']=digest(txt)
    if dev:
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,cfg)
        for key in ['auc','mrr','ndcg5','ndcg10']:assert report['dev'][key]>origin['dev'][key]
        print(report['dev'],flush=True)
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
        assert report['submission_sha256']!=origin['submission_sha256']
    assert sig==digest(SELECTED/'selection.json') and signatures()==cfg['pipeline_sha256']
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if not dev:
        stage(SELECTED/'recheck',dest,Path('output/v9'))
        inspect(Path('output/v9/prediction.zip'))

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1] in ('test','official_test'):export(sys.argv[1])
    else:raise ValueError(sys.argv[1])
