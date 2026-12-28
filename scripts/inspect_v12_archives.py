"""Compare the delivered V9 and V12 archives, including every rank and impression ID."""
from pathlib import Path
from itertools import zip_longest
import hashlib,json,sys,zipfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage_submission import digest, MIND_TEST
from scripts.residual_tree import load,ROOT
from scripts.export_v6 import DATA

def check():
    dest=ROOT.parent/'v12'
    paths=[Path(f'output/v{i}/prediction.zip') for i in (9,12)]
    meta=[json.loads(p.with_suffix('.json').read_text()) for p in paths]
    raw=DATA/'official_test/behaviors.tsv'
    assert digest(raw)==MIND_TEST[0]
    for p,m in zip(paths,meta):
        assert digest(p)==m['submission_sha256']
        assert (m['behavior_sha256'],m['impressions'],m['candidates'])==MIND_TEST
    ctx=load('official_test','ctx')
    ptr=load('official_test','ptr')
    assert len(ctx)==MIND_TEST[1] and ptr[-1]==MIND_TEST[2]
    result=np.zeros((len(ctx),4),np.int32)
    hashes=[hashlib.sha256() for _ in paths]
    with zipfile.ZipFile(paths[0]) as a,zipfile.ZipFile(paths[1]) as b:
        assert a.namelist()==b.namelist()==['prediction.txt']
        with a.open('prediction.txt') as x,b.open('prediction.txt') as y,raw.open('rb') as source:
            for i,(left,right,original) in enumerate(zip_longest(x,y,source)):
                assert left and right and original
                hashes[0].update(left)
                hashes[1].update(right)
                u,l=left.split(b' ',1)
                v,r=right.split(b' ',1)
                f=original.rstrip().split(b'\t')
                assert u==v==f[0] and int(u)==ctx[i,0]
                n=len(f[4].split())
                assert ptr[i+1]-ptr[i]==n
                p=json.loads(l)
                q=json.loads(r)
                assert sorted(p)==sorted(q)==list(range(1,n+1))
                if p!=q:
                    result[i]=[1,int(p.index(1)!=q.index(1)),sum(a!=b for a,b in zip(p,q)),sum(abs(a-b) for a,b in zip(p,q))]
                if (i+1)%500000==0:print(i+1,flush=True)
    assert i+1==len(ctx) and [h.hexdigest() for h in hashes]==[m['prediction_sha256'] for m in meta]
    d=ctx[:,2]//86400
    groups=[('all',d>0),('pair',np.diff(ptr)==2)]+[(str(day),d==day) for day in np.unique(d)]
    out={}
    for name,mask in groups:
        changed,top,moved,total=map(int,result[mask].sum(0))
        length=int(np.diff(ptr)[mask].sum())
        out[name]=dict(n=int(mask.sum()),changed=changed,top1=top,moved=moved,total=length,
                       changed_rate=changed/mask.sum(),top1_rate=top/mask.sum(),
                       moved_rate=moved/length,mean_abs_move=total/length)
        print(name,out[name],flush=True)
    assert out['pair']['changed']==0
    (dest/'v9_v12_archives.json').write_text(json.dumps(dict(sha256=[m['submission_sha256'] for m in meta],groups=out),indent=2))
if __name__=='__main__':check()
