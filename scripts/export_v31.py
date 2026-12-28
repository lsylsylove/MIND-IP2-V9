"""Export a locally validated candidate and verify it against both raw files."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_v6 import DATA,OUT,evaluate,write_hidden_ranks,pack_prediction,MIND_TEST,stage
from scripts.check_v8_submission import inspect
from scripts.consensus_v31 import V31,digest,load,WARM,V14
V27=V31.parent/"v27"

def export():
    root=V31.parent/'v31_selected'
    root.mkdir(exist_ok=True)
    choice=json.loads((V31/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in choice['sha'].items())
    keys=[V31/'choice.json',V31/'replay.json',V31/'changed_test.npy',V31/'changed_official_test.npy',V14/'early_official_test.npy',V31/'candidate_test.npy',V31/'candidate_official_test.npy',
          Path('scripts/replay_v31.py'),Path(__file__)]
    selection=dict(choice=choice,files={str(p):digest(p) for p in keys})
    lock=root/'selection.json'
    if lock.exists():assert json.loads(lock.read_text())==selection
    else:lock.write_text(json.dumps(selection,indent=2))
    for split,tag in [('test','recheck'),('official_test','official_test')]:
        dev=split=='test'
        src=DATA/split/'behaviors.tsv'
        parent=json.loads((V27.parent/'v27_selected'/tag/'report.json').read_text())
        assert parent['behavior_sha256']==digest(src)
        p=load(split,'ptr')
        scores=np.load(V31/f'candidate_{split}.npy')
        assert p[-1]==len(scores) and np.isfinite(scores).all()
        if not dev:assert (digest(src),len(p)-1,len(scores))==MIND_TEST
        keep=np.repeat(np.diff(p)!=2,np.diff(p))
        np.testing.assert_array_equal(scores[keep],np.load(V27/f'candidate_{split}.npy',mmap_mode='r')[keep])
        models=parent['models']
        rule=dict(method='consensus_low_support_pairs',code_sha256=digest(lock),
                  original=parent['pair_route'],rows=int((np.diff(p)==2).sum()),
                  flips=int(len(np.load(V31/f'changed_{split}.npy'))),limit=50,
                  checkpoint_sha256=digest(WARM/'best.pth'),scope='Change the winner only on agreement of two pair rules with fewer than 50 earlier exposures.')
        dest=root/tag
        dest.mkdir(exist_ok=True)
        txt=dest/'prediction.txt'
        print('Ranking',split,len(scores),flush=True)
        write_hidden_ranks(OUT/split,src,scores,txt,workers=10,labeled=dev)
        r=dict(split=split,impressions=len(p)-1,candidates=len(scores),models=models,pair_route=rule,
               selection_sha256=digest(lock),behavior_sha256=digest(src),prediction_sha256=digest(txt),official_score=None)
        if dev:
            r['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
            print('Independent check',r['dev'],flush=True)
            for k,want in zip(['auc','mrr','ndcg5','ndcg10'],json.loads((V31/'replay.json').read_text())['test']['dev']):
                assert abs(r['dev'][k]-want)<1.e-8 and r['dev'][k]>parent['dev'][k]
        else:
            pack_prediction(txt,dest/'prediction.zip')
            r['submission_sha256']=digest(dest/'prediction.zip')
        (dest/'report.json').write_text(json.dumps(r,indent=2))
    stage(root/'recheck',root/'official_test',Path('output/v31'))
    inspect(Path('output/v31/prediction.zip'))
if __name__=='__main__':export()
