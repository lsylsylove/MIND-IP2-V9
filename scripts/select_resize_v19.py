"""Select a conditional response only after comparisons with V16 in each period."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.resize_v19 import V19,digest
from scripts.select_kernel_v18 import select

def freeze(study):
    res=json.loads((V19/f'{study}.json').read_text())
    i=select(res)
    if i is None:return
    keys=[V19/'resize.pt',V19/f'{study}.json',V19.parent/'v16_selected/selection.json',Path(__file__),
          Path('src/resize_v19.cpp'),Path('scripts/resize_v19.py'),Path('scripts/rank_resize_v19.py'),
          Path('scripts/benchmark_v17.py'),Path('scripts/select_kernel_v18.py')]
    if study=='combined':
        keys.extend([V19.parent/'v18/kernel.pt',Path('scripts/combined_v19.py'),Path('scripts/rank_kernel_v18.py'),
                     Path('src/slate_kernel_v18.cpp'),Path('scripts/slate_kernel_v18.py')])
    cfg=dict(index=i,study=study,dev=res['15'][i]['scores'],sha={str(k):digest(k) for k in keys})
    print('Selected',i,cfg['dev'])
    (V19/f'choice_{study}.json').write_text(json.dumps(cfg,indent=2))
    return i

if __name__=='__main__':freeze('grid')
