"""Reproduce a selected candidate from checked model scores before staging it locally."""
from pathlib import Path
import hashlib,json,sys,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_v8 import OUT,V7,SELECTED,compute,inputs,load,digest
from scripts.export_v6 import DATA,write_hidden_ranks,evaluate,pack_prediction,stage,MIND_TEST,check_dev
from scripts.cache_mind import OUT as CACHE

def signatures():
    h=hashlib.sha256()
    for name in ['scripts/export_v8.py','scripts/select_v8.py','scripts/predict_v8.py','scripts/neural_v8.py',
                 'scripts/tree_v8.py','src/return_evidence.cpp','src/rank_writer.py','src/submission.py',
                 'scripts/build_v8.py','scripts/score_calibration_v7.py','scripts/fast_tree.py','src/tree_score.cu']:
        h.update(Path(name).read_bytes())
    return h.hexdigest()

def export(split):
    dev=split=='test'
    tag='recheck' if dev else 'official_test'
    origin=json.loads((V7/tag/'report.json').read_text())
    cfg=json.loads((SELECTED/'selection.json').read_text())
    sig=digest(SELECTED/'selection.json')
    info=json.loads((OUT/f'pred_{split}.json').read_text())
    assert cfg['code']==digest(Path('scripts/select_v8.py'))
    assert cfg['v7']==origin['selection_sha256']==digest(V7/'selection.json')
    assert cfg['dev_prediction']==digest(OUT/'pred_test.npy')
    pipeline=signatures()
    if not dev:
        val=json.loads((SELECTED/'recheck/report.json').read_text())
        check_dev(val,cfg)
        assert val['selection_sha256']==sig and val['pipeline_sha256']==pipeline
        saved=json.loads((OUT/'pred_test.json').read_text())
        assert info['weights']==saved['weights'] and info['code']==saved['code']
    data=inputs(split)
    scores=compute(data,cfg)
    if not np.isfinite(scores).all():raise ValueError('Invalid scores')
    models={k:dict(v) for k,v in origin['models'].items() if v['weight']>0}
    for k,v in models.items():
        if k.endswith('v7_return_calibration/learned14'):
            v['weight']*=1-cfg['nn']-cfg['tree']
    for key,name,checkpoint in [('nn','full14','best.pth'),('tree','trees14','model.txt')]:
        models[str(OUT/name)]=dict(weight=cfg[key]*cfg['scale'],checkpoint_sha256=digest(OUT/name/checkpoint),
                                   config_sha256=digest(OUT/name/'config.json'))
    src=DATA/split/'behaviors.tsv'
    pair=dict(method='prior_returns_'+cfg['pair'],code_sha256=pipeline,rows=len(data[-1][0]))
    report=dict(split=split,selection_sha256=sig,pipeline_sha256=pipeline,models=models,pair_route=pair,
                impressions=len(load(split,'ctx')),candidates=len(scores),behavior_sha256=digest(src),official_score=None)
    if not dev and (report['behavior_sha256'],report['impressions'],len(scores))!=MIND_TEST:
        raise ValueError('Raw test set changed')
    assert report['behavior_sha256']==origin['behavior_sha256']
    dest=SELECTED/tag
    dest.mkdir(exist_ok=False)
    np.save(dest/'scores.npy',scores)
    txt=dest/'prediction.txt'
    print('Validating ranks',split,len(scores),flush=True)
    write_hidden_ranks(CACHE/split,src,scores,txt,workers=8,labeled=dev)
    report['prediction_sha256']=digest(txt)
    if dev:
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,cfg)
        for key in ['auc','mrr','ndcg5','ndcg10']:
            assert report['dev'][key]>origin['dev'][key]
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
    assert sig==digest(SELECTED/'selection.json') and signatures()==pipeline
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if not dev:stage(SELECTED/'recheck',dest,Path('output/v8'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['test','official_test'])
    export(p.parse_args().split)
