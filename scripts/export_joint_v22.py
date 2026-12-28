"""Export a locally validated candidate and verify it against both raw files."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_v6 import DATA,OUT,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect
from scripts.unify_v22 import V22,digest,load
V21=V22.parent/"v21"

def export():
    root=V22.parent/'v22_selected'
    root.mkdir(exist_ok=True)
    choice=json.loads((V22/'blend_choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in choice['sha'].items())
    keys=[V22/'blend_choice.json',V22/'candidate_test.npy',V22/'candidate_official_test.npy',
          Path('scripts/replay_joint_v22.py'),Path(__file__)]
    selection=dict(choice=choice,files={str(p):digest(p) for p in keys})
    lock=root/'selection.json'
    if lock.exists():assert json.loads(lock.read_text())==selection
    else:lock.write_text(json.dumps(selection,indent=2))
    for split,tag in [('test','recheck'),('official_test','official_test')]:
        dev=split=='test'
        src=DATA/split/'behaviors.tsv'
        parent=json.loads((V21.parent/'v21_selected'/tag/'report.json').read_text())
        assert parent['behavior_sha256']==digest(src)
        p=load(split,'ptr')
        scores=np.load(V22/f'candidate_{split}.npy')
        assert p[-1]==len(scores) and np.isfinite(scores).all()
        if not dev:assert (digest(src),len(p)-1,len(scores))==MIND_TEST
        keep=np.repeat(np.diff(p)<=40,np.diff(p))
        np.testing.assert_array_equal(scores[keep],np.load(V21/f'candidate_{split}.npy',mmap_mode='r')[keep])
        models=parent['models']
        for path,sha in choice['sha'].items():
            if path.endswith('.pt'):
                assert choice['index']==11
                models[path]=dict(weight=.35,checkpoint_sha256=sha,config_sha256=digest(lock),
                                  scope='For 41+ candidates replace V10 conditional, V11 and V12 profile terms with joint reader term. Keep V10 direct and V9 personal at 0.85.')
        dest=root/tag
        dest.mkdir(exist_ok=True)
        txt=dest/'prediction.txt'
        print('Ranking',split,len(scores),flush=True)
        write_hidden_ranks(OUT/split,src,scores,txt,workers=10,labeled=dev)
        r=dict(split=split,impressions=len(p)-1,candidates=len(scores),models=models,pair_route=parent['pair_route'],
               selection_sha256=digest(lock),behavior_sha256=digest(src),prediction_sha256=digest(txt),official_score=None)
        if dev:
            r['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
            print('Independent check',r['dev'],flush=True)
            for k,want in zip(['auc','mrr','ndcg5','ndcg10'],choice['dev']):
                assert abs(r['dev'][k]-want)<1.e-8 and r['dev'][k]>parent['dev'][k]
        else:
            pack_prediction(txt,dest/'prediction.zip')
            r['submission_sha256']=digest(dest/'prediction.zip')
        (dest/'report.json').write_text(json.dumps(r,indent=2))
    stage(root/'recheck',root/'official_test',Path('output/v22'))
    inspect(Path('output/v22/prediction.zip'))
if __name__=='__main__':export()
