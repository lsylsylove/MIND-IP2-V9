"""Replay the V34 calibration, preserving the fixed V31 two-item decision."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.aggregate_v34 import V34,STORE,query,load,digest,get
from scripts.rank_v34 import predict,SCALES
from scripts.metrics_v10 import metrics
from scripts.compare_transfer import change

def replay(split):
    cfg=json.loads((V34/'choice.json').read_text())
    assert all(digest(Path(k))==v for k,v in cfg['sha'].items())
    parent=json.loads((V34.parent/'v31_selected/selection.json').read_text())
    src=V34.parent/f'v31/candidate_{split}.npy'
    assert digest(src)==parent['files'][str(src)]
    ctx,p=load(split,'ctx'),load(split,'ptr')
    w=np.diff(p)
    z=get(31,split)
    scores=z.copy()
    assert len(scores)==p[-1] and cfg['column']==cfg['index']//3 and cfg['alpha']==SCALES[cfg['index']%3]
    assert cfg['index']==1
    update=np.zeros(len(w),bool)
    report={'features':{},'days':{}}
    for day in np.unique(ctx[:,2]//86400):
        s,r,width,pos=query(day)
        assert s==split and not update[r].any()
        update[r]=True
        np.testing.assert_array_equal(z[pos],get(27,split)[pos])
        raw=predict(day)
        if split=='test':
            np.testing.assert_array_equal(raw,np.load(V34/'pred_15.npy',mmap_mode='r'))
        d=cfg['alpha']*raw[:,cfg['column']]
        scores[pos]+=d
        manifest=STORE/f'aggregate_{day}.json'
        report['features'][str(manifest)]=digest(manifest)
        report['days'][str(day)]=dict(rows=len(r),candidates=len(pos),quantiles=np.percentile(d,[1,50,99]).tolist())
        print('Updated',day,report['days'][str(day)],flush=True)
        del raw,d
    np.testing.assert_array_equal(update,w>2)
    assert np.isfinite(scores).all()
    keep=np.repeat(w<=2,w)
    np.testing.assert_array_equal(scores[keep],z[keep])
    if split=='test':
        y=load(split,'labels')
        base=metrics(p,y,z)
        new=metrics(p,y,scores)
        delta=new-base
        ref=json.loads((V34/'grid.json').read_text())['15'][cfg['index']]
        np.testing.assert_allclose(delta.mean(0),ref['gains'],atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(base[w<=2],new[w<=2])
        assert (delta.mean(0)>0).all()
        report.update(dev=new.mean(0).tolist(),gain=delta.mean(0).tolist(),reader=change(ctx[:,1],delta[:,0]),
                      time=change(ctx[:,2]//1800,delta[:,0]))
        print('Dev vs V31',report['dev'],report['gain'],report['time'],flush=True)
    path=V34/f'candidate_{split}.npy'
    if path.exists():np.testing.assert_array_equal(np.load(path,mmap_mode='r'),scores)
    else:np.save(path,scores)
    report['sha256']=digest(path)
    (V34/f'replay_{split}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    for s in sys.argv[1:] or ['test','official_test']:
        if s not in ('test','official_test'):raise ValueError('Unexpected split')
        replay(s)
