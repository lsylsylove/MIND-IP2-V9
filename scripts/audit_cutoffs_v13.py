"""Audit the true article cutoff of the day-14 fit against raw MIND text."""
from pathlib import Path
import sys,json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_mind import ROOT as DATA
BASE=Path('outputs/rerank/v13')
def rows():
    with (DATA/'train/behaviors.tsv').open('rb') as f:
        for line in f:
            imp,uid,ts,hist,items=line.rstrip(b'\r\n').split(b'\t')
            date,clock,ap=ts.split()
            day=int(date.split(b'/')[1])
            hour=int(clock.split(b':')[0])%12+12*(ap==b'PM')
            yield day,hour,items

def run():
    prefix=set()
    morning=set()
    for day,hour,items in rows():
        if day<=12:prefix.update(i[:-2] for i in items.split())
        elif day==14 and hour<17:
            names=items.split()
            if len(names)>2:morning.update(i[:-2] for i in names)
    counts=Counter()
    for day,hour,items in rows():
        if day!=14:continue
        names=[i[:-2] for i in items.split()]
        if len(names)<=2:continue
        cold=sum(i not in prefix for i in names)*2>len(names)
        counts['all']+=1
        counts['cold']+=int(cold)
        counts['cold_long']+=int(cold and len(names)>40)
        if hour>=17:
            counts['late']+=1
            counts['original_cold']+=int(cold)
            counts['after_training_cold']+=int(sum(i not in morning for i in names)*2>len(names))
    print(dict(counts),flush=True)
    saved=json.loads((BASE/'novelty.json').read_text())['14_late']
    assert counts['late']==saved['all']['n'] and counts['original_cold']==saved['original_cold']['n']
    assert counts['after_training_cold']==saved['majority_new']['n']
    assert counts['cold']==396459 and counts['cold_long']==143735
    (BASE/'raw_cutoffs.json').write_text(json.dumps(counts,indent=2))
if __name__=='__main__':run()
