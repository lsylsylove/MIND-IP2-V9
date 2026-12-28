"""Compare the published archives row by row and check coverage against raw data."""
import sys,json,zipfile,itertools,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage_submission import MIND_TEST,digest
from scripts.cache_mind import ROOT as DATA

def audit(old='v14',new='v15'):
    paths=[Path('output')/tag/'prediction.zip' for tag in [old,new]]
    src=DATA/'official_test/behaviors.tsv'
    meta=json.loads(paths[1].with_suffix('.json').read_text())
    assert digest(src)==MIND_TEST[0] and digest(paths[1])==meta['submission_sha256']
    h=hashlib.sha256()
    n=total=changed=top=large=wide_top=0
    with zipfile.ZipFile(paths[0]) as a,zipfile.ZipFile(paths[1]) as b,src.open('rb') as raw:
        assert a.namelist()==b.namelist()==['prediction.txt']
        with a.open('prediction.txt') as earlier,b.open('prediction.txt') as later:
            for line,prev,now in itertools.zip_longest(raw,earlier,later):
                if line is None or prev is None or now is None:raise ValueError('Unequal archive coverage')
                h.update(now)
                fields=line.rstrip().split(b'\t')
                width=len(fields[4].split())
                imp,ranks=now.split(b' ',1)
                if imp!=fields[0] or not prev.startswith(imp+b' '):raise ValueError('Wrong impression')
                values=json.loads(ranks)
                if sorted(values)!=list(range(1,width+1)):raise ValueError('Wrong rank permutation')
                n+=1;total+=width
                large+=width>40
                if now!=prev:
                    if width<=2:raise ValueError('Short-list drift')
                    changed+=1
                    shifted=values.index(1)!=json.loads(prev.split(b' ',1)[1]).index(1)
                    top+=shifted
                    wide_top+=shifted and width>40
    assert h.hexdigest()==meta['prediction_sha256'] and (n,total)==MIND_TEST[1:]
    info=dict(old=old,new=new,rows=n,candidates=total,changed=changed,top1=top,top1_share=top/n,
              long_rows=large,long_top1=wide_top,long_top1_share=wide_top/large,sha256=meta['submission_sha256'])
    print(info)
    (Path('outputs/rerank')/new/f'archive_vs_{old}.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':audit(*sys.argv[1:])
