"""Apply corrections selected on day 14 to the frozen V6 dev prediction."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_return_calibration import construct,corpus,DATA,ROOT,load
from scripts.score_v6 import full_metrics
from scripts.compare_transfer import change
from scripts.stage_submission import digest

OUT=ROOT.parent/'v7_return_calibration'

def features(split='test'):
    early=json.loads((ROOT/'early.json').read_text())
    run=Path(early['run'])
    assert early['last_day']==11 and not early['ip2'] and early['checkpoint_sha256']==digest(run/'best.pth')
    assert early['sha256']==digest(ROOT/'early.npy')
    paths=[ROOT/'early.npy',run/'dev.npy']
    splits=['train','test']
    if split=='official_test':
        paths.append(OUT/'early_official_test.npy')
        splits.append(split)
        report=json.loads(paths[-1].with_suffix('.json').read_text())
        assert report['checkpoint_sha256']==early['checkpoint_sha256'] and report['sha256']==digest(paths[-1])
    ctx,p,c=corpus(splits)
    prev=np.load(DATA/'transitions/previous.npy')[:len(ctx)]
    off=np.load(DATA/'transitions/offsets.npy')[:len(ctx)+1]
    prob=np.load(ROOT/'structural/pred.npy')[:off[-1]]
    neural=np.concatenate([np.load(f) for f in paths])
    print('Processing previous visits',len(ctx),len(neural),flush=True)
    values=construct(ctx,p,c,prev,off,prob,neural)
    size=load(split,'ptr')[-1]
    return values[-size:].copy()

def check():
    v=features()
    if not np.isfinite(v).all():raise ValueError('nonfinite')
    p,y,ctx,ids=[load('test',k) for k in ['ptr','labels','ctx','cand']]
    seen=np.bincount(load('train','cand'),minlength=ids.max()+1)>0
    w=np.diff(p)
    cold=np.add.reduceat(seen[ids],p[:-1],dtype=np.int32)*2<w
    v[np.repeat(w<=2,w)]=0
    base=np.load(ROOT.parent/'v6_selected/recheck/scores.npy')
    old=full_metrics(p,y,base)
    np.testing.assert_allclose(old[:,0].mean(),.7972400067467545,atol=1e-10,rtol=0)
    results=[]
    for col,weight in [(4,.25),(5,.75),(6,.75),(9,.75),(5,.375),(6,.375),(9,.375),(-1,.25),(-1,.50)]:
        correction=v[:,col] if col>=0 else v[:,[5,6,9]].mean(1)
        updated=full_metrics(p,y,base+np.float32(weight)*correction)
        diff=updated[:,0]-old[:,0]
        report=dict(column=col,weight=weight,**change(ctx[:,1],diff),metrics=updated.mean(0).tolist(),
                    late=diff[ctx[:,2]%86400>=17*3600].mean(),cold=diff[cold].mean(),
                    empty=diff[ctx[:,3]==0].mean(),wide=diff[w>40].mean())
        results.append(report)
        print(report,flush=True)
    (OUT/'dev_report.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    check()
