"""Write raw-label dev and hidden-test rankings for the frozen session correction."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_v6 import DATA,OUT,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect
from scripts.rank_session_v14 import V14,digest,load

def export():
    root=V14.parent/'v14_selected'
    root.mkdir(exist_ok=True)
    selection=dict(weight=.25,files={str(p):digest(p) for p in [
        V14/'session_net1427.pt',V14/'session_net9137.pt',V14/'session_grid.json',V14/'no_refresh.json',
        V14.parent/'v12_selected/selection.json',Path('scripts/replay_session_v14.py'),
        Path('scripts/rank_session_v14.py'),Path('src/session_v14.cpp'),Path('scripts/session_v14.py'),
        V14/'candidate_test.npy',V14/'candidate_official_test.npy']})
    lock=root/'selection.json'
    if lock.exists():assert json.loads(lock.read_text())==selection
    else:lock.write_text(json.dumps(selection,indent=2))
    for split,tag in [('test','recheck'),('official_test','official_test')]:
        dev=split=='test'
        src=DATA/split/'behaviors.tsv'
        origin=V14.parent/'v12_selected'/tag
        parent=json.loads((origin/'report.json').read_text())
        assert parent['behavior_sha256']==digest(src)
        p=load(split,'ptr')
        scores=np.load(V14/f'candidate_{split}.npy')
        assert p[-1]==len(scores) and np.isfinite(scores).all()
        if not dev:assert (digest(src),len(p)-1,len(scores))==MIND_TEST
        keep=np.repeat(np.diff(p)<=2,np.diff(p))
        np.testing.assert_array_equal(scores[keep],np.load(origin/'scores.npy',mmap_mode='r')[keep])
        models=parent['models']
        for seed in [1427,9137]:
            path=V14/f'session_net{seed}.pt'
            models[str(path)]=dict(weight=.125,checkpoint_sha256=digest(path),config_sha256=digest(lock))
        dest=root/tag
        dest.mkdir(exist_ok=True)
        txt=dest/'prediction.txt'
        print('Ranking',split,len(scores),flush=True)
        write_hidden_ranks(OUT/split,src,scores,txt,workers=6,labeled=dev)
        r=dict(split=split,impressions=len(p)-1,candidates=len(scores),models=models,pair_route=parent['pair_route'],
               selection_sha256=digest(lock),behavior_sha256=digest(src),prediction_sha256=digest(txt),official_score=None)
        if dev:
            r['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
            assert abs(r['dev']['auc']-.8061171168821345)<1e-8
            for k in ['auc','mrr','ndcg5','ndcg10']:assert r['dev'][k]>parent['dev'][k]
        else:
            pack_prediction(txt,dest/'prediction.zip')
            r['submission_sha256']=digest(dest/'prediction.zip')
        (dest/'report.json').write_text(json.dumps(r,indent=2))
    stage(root/'recheck',root/'official_test',Path('output/v14'))
    inspect(Path('output/v14/prediction.zip'))
if __name__=='__main__':export()
