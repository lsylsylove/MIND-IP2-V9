"""Check archived impression order, rank permutations and scope of changes."""
from pathlib import Path
import json,sys,zipfile,hashlib,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage_submission import digest,MIND_TEST
from scripts.cache_mind import ROOT as DATA

def audit(version=34,parent=31):
    src=DATA/'official_test/behaviors.tsv'
    path=Path(f'output/v{version}/prediction.zip')
    prev=Path(f'output/v{parent}/prediction.zip')
    meta=json.loads(path.with_suffix('.json').read_text())
    parent_meta=json.loads(prev.with_suffix('.json').read_text())
    assert digest(src)==MIND_TEST[0] and digest(path)==meta['submission_sha256']
    assert digest(prev)==parent_meta['submission_sha256'] and meta['pair_route']==parent_meta['pair_route']
    n=items=unchanged=pairs=top=changed_wide=0
    h=hashlib.sha256()
    with zipfile.ZipFile(prev) as a,zipfile.ZipFile(path) as b,src.open('rb') as raw:
        assert a.namelist()==b.namelist()==['prediction.txt']
        with a.open('prediction.txt') as early,b.open('prediction.txt') as current:
            for line,v,w in itertools.zip_longest(raw,early,current):
                if line is None or v is None or w is None:raise ValueError('Row coverage mismatch')
                h.update(w)
                fields=line.rstrip().split(b'\t')
                imp,old=v.split(b' ',1)
                ident,new=w.split(b' ',1)
                if not (imp==ident==fields[0]):raise ValueError('Impression order mismatch')
                size=len(fields[4].split())
                ranks=json.loads(new)
                if sorted(ranks)!=list(range(1,size+1)):raise ValueError('Invalid rank permutation')
                if size<=2 and old!=new:raise ValueError('Unexpected change to a short list')
                if old!=new:
                    top+=int(ranks.index(1)!=json.loads(old).index(1))
                    changed_wide+=int(size>40)
                else:unchanged+=1
                pairs+=int(size==2)
                n+=1
                items+=size
    assert (n,items)==MIND_TEST[1:] and h.hexdigest()==meta['prediction_sha256']
    info=dict(rows=n,candidates=items,unchanged=unchanged,changed=n-unchanged,top1_changed=top,
              changed_wide=changed_wide,unchanged_pairs=pairs,sha256=meta['submission_sha256'])
    print(info,flush=True)
    path=Path(f'outputs/rerank/v{version}/archive_vs_v{parent}.json')
    path.write_text(json.dumps(info,indent=2))
if __name__=='__main__':audit(*map(int,sys.argv[1:]))
