"""Compare new models with a frozen V3 baseline on the identical dev set."""
import argparse
from pathlib import Path

from select_routed import BASE,OUT,evaluate_grid


def candidate_weights():
    # IP2, V3 depth, V3 hybrid, V3 content, slate model, V4 hybrid, V4 content.
    yield [.1,.1,.4,.4,0,0,0]
    for ip,depth in ((.1,.1),(.1,0),(0,0)):
        rest=1-ip-depth
        for slate,hybrid,content in ((0,.5,.5),(.25,.25,.5),(.1,.45,.45),(.2,.4,.4),
                                     (.35,.35,.3),(0,.6,.4),(0,.4,.6),(.3,.1,.6),(.5,0,.5)):
            for retain in (0,.25,.5):
                add=rest*(1-retain)
                yield [ip,depth,rest*retain/2,rest*retain/2,add*slate,add*hybrid,add*content]
    for weight in (.15,.30,.45):
        for model in range(3):
            new=[0.,0.,0.]
            new[model]=weight
            yield [.1,.1,.4-weight/2,.4-weight/2,*new]
    yield [.1,0,0,.4,.5,0,0]
    yield [.1,0,.2,0,.2,.1,.4]
    yield [.1,0,0,.2,.2,.3,.2]


def select(out,cache,device):
    v3=BASE/'v3_selected'
    runs=[v3/'hybrid_depth',v3/'hybrid_joint',v3/'content_neighbors',
          BASE/'hybrid_slate_auc',BASE/'hybrid_v4',BASE/'content_v4']
    for source in runs[3:]:
        if source.with_suffix('.exit').read_text().strip()!='0':
            raise RuntimeError(f'Unfinished training for {source}')
    out.mkdir(parents=True,exist_ok=False)
    dst=[out/run.name for run in runs]
    evaluate_grid(out,runs,dst,cache,device,list(candidate_weights()),.780382850149423)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'v4_selected')
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    select(a.out,a.cache,a.device)
