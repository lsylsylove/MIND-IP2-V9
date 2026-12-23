"""Choose a V5 blend with explicit V4 controls on both parts of the validation day."""
import argparse
from pathlib import Path
from select_routed import evaluate_grid,BASE,OUT


def initial_grid():
    # Columns are original IP2, V4 slate, V4 hybrid, V4 content, V5 fusion, V5 content.
    yield [0,.2,.4,.4,0,0]
    for fusion in (.1,.2,.3,.4,.5,.6,.75):
        remain=1-fusion
        for slate,hybrid in ((.2,.4),(0,.6),(0,.4),(.1,.25)):
            for new_text in (0,.5,1.):
                text=remain*(1-slate-hybrid)
                yield [0,remain*slate,remain*hybrid,text*(1-new_text),fusion,text*new_text]
    for new_text in (.1,.2,.3,.4):
        yield [0,.2,.4,.4-new_text,0,new_text]
    yield [0,0,0,0,1,0]
    yield [0,0,0,0,0,1]


def grid():
    for row in initial_grid():
        yield row+[0.]
    # Train a second long-history model using only the two frozen semantic spaces.
    for bge in (.15,.25,.35,.45,.55,.7):
        remain=1-bge
        for slate,hybrid,text,fusion,warm in (
                (.2,.4,.4,0,0),(0,.3,.2,.5,0),(0,0,0,1,0),(.1,.2,.1,.5,.1),
                (0,.2,0,.6,.2),(.15,.25,0,.6,0),(0,.5,0,.5,0),(0,0,.25,.75,0)):
            yield [0,remain*slate,remain*hybrid,remain*text,remain*fusion,remain*warm,bge]
    yield [0,0,0,0,0,0,1]


def select(out,cache,device):
    v4=BASE/'v4_selected'
    runs=[v4/'hybrid_slate_auc',v4/'hybrid_v4',v4/'content_v4',BASE/'fusion_v5',BASE/'content_v5',BASE/'bge_v5']
    for source in runs[3:]:
        if source.with_suffix('.exit').read_text().strip()!='0':
            raise RuntimeError(f'Unfinished training for {source}')
    out.mkdir(parents=True,exist_ok=False)
    dst=[out/run.name for run in runs]
    evaluate_grid(out,runs,dst,cache,device,list(grid()),.7832858760945556,check_late=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'v5_selected')
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    select(a.out,a.cache,a.device)
