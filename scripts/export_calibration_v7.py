"""Rebuild the winning dev and hidden-test rankings from verified calibration caches."""
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.select_calibration_v7 import inputs,mix,OUT,BASE,RUNS,load,digest
from scripts.export_v6 import code_hash,check_dev,DATA,write_hidden_ranks,evaluate,pack_prediction,stage,MIND_TEST
from scripts.cache_mind import OUT as CACHE

def fingerprint():
    h=hashlib.sha256(code_hash().encode())
    for f in ('scripts/select_calibration_v7.py','scripts/export_calibration_v7.py','scripts/score_calibration_v7.py',
              'scripts/fit_calibration_v7.py','scripts/audit_return_calibration.py','src/return_calibration.cpp'):
        h.update(Path(f).read_bytes())
    return h.hexdigest()

def export(split):
    dev=split=='test'
    sig=digest(OUT/'selection.json')
    sel=json.loads((OUT/'selection.json').read_text())
    base=BASE/('recheck' if dev else 'official_test')
    original=json.loads((base/'report.json').read_text())
    assert sel['base_sha256']==original['selection_sha256']==digest(BASE/'selection.json')
    assert original['split']==split and original['pair_route']['code_sha256']==code_hash()
    path=RUNS[0].parent/f'calibration_{split}.npy'
    info=json.loads(path.with_suffix('.json').read_text())
    assert info['split']==split and info['sha256']==digest(path) and info['selection']==sel['base_sha256']
    assert info['models']==sel['model_sha256'] and all(digest(Path(k))==v for k,v in info['code'].items())
    if not dev:
        ref=json.loads((OUT/'recheck/report.json').read_text())
        check_dev(ref,sel)
        assert ref['selection_sha256']==sig and ref['pipeline_sha256']==fingerprint()
        cfg=json.loads((RUNS[0].parent/'calibration_test.json').read_text())
        assert all(info[k]==cfg[k] for k in ['models','code','selection','prior','early'])
    data=inputs(split)
    terms=np.load(path,mmap_mode='r')
    assert terms.shape==(2,int(data[-1].sum()))
    f=sel['full']
    scores=mix(data,(1-f)*terms[0]+f*terms[1],sel)
    assert np.isfinite(scores).all()
    models={}
    for key,row in original['models'].items():
        row=row.copy()
        name=Path(key).name
        if key in json.loads((BASE/'selection.json').read_text())['base']:
            row['weight']=row['weight']*(1-sel['neural'])/.6
        elif name=='fusion_revisit_v6': row['weight']=sel['neural']
        elif name!='structural': row['weight']*=sel['old']
        models[key]=row
    for i,k in enumerate(RUNS):
        assert digest(k/'model.txt')==info['models'][str(k)]
        if dev:
            assert sel['dev_sha256'][str(k)]==digest(k/'test_delta.npy')
            np.testing.assert_array_equal(terms[i],np.load(k/'test_delta.npy'))
        models[str(k)]=dict(weight=sel['alpha']*[1-f,f][i],checkpoint_sha256=digest(k/'model.txt'),
                            config_sha256=digest(k/'gain.json'))
    dest=OUT/('recheck' if dev else 'official_test')
    dest.mkdir(exist_ok=False)
    src=DATA/split/'behaviors.tsv'
    txt=dest/'prediction.txt'
    report=dict(split=split,impressions=len(load(split,'ctx')),candidates=len(scores),
                behavior_sha256=digest(src),models=models,selection_sha256=sig,
                pipeline_sha256=fingerprint(),pair_route=original['pair_route'],official_score=None)
    if not dev and (report['behavior_sha256'],report['impressions'],len(scores))!=MIND_TEST:
        raise ValueError('Unrecognized test data')
    assert original['behavior_sha256']==report['behavior_sha256']
    np.save(dest/'scores.npy',scores)
    print('Checking',split,len(scores),flush=True)
    write_hidden_ranks(CACHE/split,src,scores,txt,workers=8,labeled=dev)
    report['prediction_sha256']=digest(txt)
    if dev:
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,sel)
        assert report['dev']['auc']>original['dev']['auc']
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
    assert report['pipeline_sha256']==fingerprint() and sig==digest(OUT/'selection.json')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if not dev:
        stage(OUT/'recheck',dest,Path('output/v7'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['test','official_test'])
    export(p.parse_args().split)
