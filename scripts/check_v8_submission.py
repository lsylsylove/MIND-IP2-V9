"""Validate released ZIPs and quantify output drift without hidden labels."""
from pathlib import Path
import hashlib,json,sys,zipfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage_submission import digest,MIND_TEST
from scripts.select_v8 import load,V7,SELECTED

def inspect(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==meta['submission_sha256']
    assert (meta['behavior_sha256'],meta['impressions'],meta['candidates'])==MIND_TEST
    count=0
    h=hashlib.sha256()
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==['prediction.txt']
        with z.open('prediction.txt') as stream:
            for part in iter(lambda:stream.read(2**20),b''):
                h.update(part)
                count+=part.count(b'\n')
    assert h.hexdigest()==meta['prediction_sha256'] and count==meta['impressions']
    print(path.resolve(),count,meta['submission_sha256'],meta['local_dev']['auc'],flush=True)
    return meta

def compare(split):
    p=load(split,'ptr')
    ctx=load(split,'ctx')
    w=np.diff(p)
    folder='recheck' if split=='test' else split
    changed=[]
    for start in range(0,len(w),50000):
        stop=min(len(w),start+50000)
        cut=p[start:stop+1]-p[start]
        def top(root):
            z=np.load(root/folder/'scores.npy',mmap_mode='r')[p[start]:p[stop]]
            if not np.isfinite(z).all():raise ValueError('Nonfinite predictions')
            peak=np.maximum.reduceat(z,cut[:-1])
            hits=np.flatnonzero(z==np.repeat(peak,np.diff(cut)))
            return hits[np.searchsorted(hits,cut[:-1])]
        changed.append(top(V7)!=top(SELECTED))
    diff=np.concatenate(changed)
    day=ctx[:,2]//86400
    out={}
    for d in np.unique(day):
        keep=day==d
        row=dict(n=int(keep.sum()),top1_changed=float(diff[keep].mean()),
                 pair_changed=float(diff[keep&(w==2)].mean()),long_list_changed=float(diff[keep&(w>40)].mean()))
        out[str(d)]=row
        print(d,row,flush=True)
    assert not diff[w==1].any()
    return out

if __name__=='__main__':
    reports=[inspect(Path(f'output/v{i}/prediction.zip')) for i in (7,8)]
    assert reports[0]['submission_sha256']!=reports[1]['submission_sha256']
    assert reports[1]['selection_sha256']==digest(SELECTED/'selection.json')
    assert all(reports[1]['local_dev'][k]>reports[0]['local_dev'][k] for k in ('auc','mrr','ndcg5','ndcg10'))
    stats={key:compare(key) for key in ('test','official_test')}
    (SELECTED/'official_test/shift_vs_v7.json').write_text(json.dumps(stats,indent=2))
