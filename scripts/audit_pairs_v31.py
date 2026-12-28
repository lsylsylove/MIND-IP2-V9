"""Check every row against the submitted test input and the previous ranking file."""
import hashlib,itertools,json,sys,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage_submission import MIND_TEST,digest
from scripts.cache_mind import ROOT as DATA
from scripts.consensus_v31 import V31,load

def check(old,new,n,should_change):
    a=json.loads(old)
    b=json.loads(new)
    if sorted(b)!=list(range(1,n+1)):
        raise ValueError('Not a rank permutation')
    if should_change:
        if n!=2 or a!=b[::-1] or a==b:
            raise ValueError('Expected an exact pair swap')
    elif a!=b:
        raise ValueError('Unexpected change outside the selected rows')

def audit():
    src=DATA/'official_test/behaviors.tsv'
    path=Path('output/v31/prediction.zip')
    prev=Path('output/v27/prediction.zip')
    meta=json.loads(path.with_suffix('.json').read_text())
    assert digest(src)==MIND_TEST[0] and digest(path)==meta['submission_sha256']
    assert digest(prev)==json.loads(prev.with_suffix('.json').read_text())['submission_sha256']
    rows=np.load(V31/'changed_official_test.npy')
    changed=set(rows.tolist())
    assert len(changed)==len(rows)==meta['pair_route']['flips']
    # Recompute the number of earlier pair observations directly using sorted timestamps.
    pairs={}
    for split in ['train','test','official_test']:
        p=load(split,'ptr')
        ctx=load(split,'ctx')
        cand=load(split,'cand')
        q=np.flatnonzero(np.diff(p)==2)
        ids=np.sort(cand[p[q,None]+np.arange(2)],axis=1)
        for r,(a,b) in zip(q,ids):pairs.setdefault((int(a),int(b)),[]).append(int(ctx[r,2]))
    for v in pairs.values():v.sort()
    n=items=flips=0
    seen=[]
    h=hashlib.sha256()
    with zipfile.ZipFile(prev) as a,zipfile.ZipFile(path) as b,src.open('rb') as raw:
        assert a.namelist()==b.namelist()==['prediction.txt']
        with a.open('prediction.txt') as early,b.open('prediction.txt') as current:
            for i,(line,v,w) in enumerate(itertools.zip_longest(raw,early,current)):
                if line is None or v is None or w is None:raise ValueError('Row coverage mismatch')
                h.update(w)
                fields=line.rstrip().split(b'\t')
                imp,old=v.split(b' ',1)
                ident,new=w.split(b' ',1)
                if not (imp==ident==fields[0]):raise ValueError('Impression order mismatch')
                articles=fields[4].split()
                size=len(articles)
                hit=i in changed
                check(old,new,size,hit)
                if hit:
                    import bisect
                    k=tuple(sorted(int(x[1:]) for x in articles))
                    support=bisect.bisect_left(pairs[k],int(ctx[i,2]))
                    if support>=50:raise ValueError('Pair too frequent for a swap')
                    seen.append(support)
                    flips+=1
                n+=1
                items+=size
    assert (n,items)==MIND_TEST[1:] and flips==len(rows)
    assert h.hexdigest()==meta['prediction_sha256']
    info=dict(rows=n,candidates=items,swaps=flips,largest_prior_count=max(seen),
              unchanged=n-flips,sha256=meta['submission_sha256'])
    print(info,flush=True)
    (V31/'archive_vs_v27.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':audit()
