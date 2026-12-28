"""Isolate the validation-only history change and other score changes shared with test."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.metrics_v10 import metrics
from scripts.select_v12 import V12, load, cold_rows, correction, personal, adjust
from scripts.compare_transfer import change


def diagnose():
    p,ctx,c,y=[load('test',k) for k in ('ptr','ctx','cand','labels')]
    w=np.diff(p)
    cold=cold_rows(c,p,15)
    mask=np.repeat(w>2,w)
    uid=ctx[:,1]
    z={str(d):np.load(V12.parent/f'v{d}_selected/recheck/scores.npy') for d in (9,10,11,12)}
    hist=np.load(V12/'updated_history_delta.npy')
    profile=correction(15,json.loads((V12/'linear.json').read_text()))
    raw=personal('test')[mask]
    chosen=json.loads((V12.parent/'v12_selected/selection.json').read_text())
    assert not hist[~mask].any()
    for key in ('9','10','11'):
        z[key+'+history']=z[key]+hist
    for name,baseline,pw,scale in [('test_path','11',chosen['personal'],1),('weight_only','11+history',chosen['personal'],0),
                                    ('replay','11+history',chosen['personal'],1)]:
        a=z[baseline].copy()
        a[mask]=adjust(a[mask],pw,raw,profile,np.repeat(cold,w)[mask],scale*chosen['normal'],scale*chosen['novel'])
        z[name]=a
    np.testing.assert_array_equal(z.pop('replay'),z['12'])
    values={k:metrics(p,y,a)[:,0] for k,a in z.items()}
    output={}
    for label,group in [('all',w>0),('cold',cold&(w>2)),('warm',~cold&(w>2)),('long',w>40),('pairs',w==2),
                        ('cold_long',cold&(w>40)),('cold_3_10',cold&(w>2)&(w<=10))]:
        vals={k:a[group].mean() for k,a in values.items()}
        entry=dict(auc=vals,n=int(group.sum()))
        for k,x,b in [('full','12','9'),('equal_history','12','9+history'),('no_refresh','test_path','9'),
                      ('refresh_only','9+history','9'),('V12_profile','12','weight_only')]:
            diff=(values[x]-values[b])[group]
            stat=change(uid[group],diff)
            stat.update(wins=int((diff>0).sum()),losses=int((diff<0).sum()))
            time=ctx[group,2]//1800
            if len(np.unique(time))>1:stat['half_hour_ci']=change(time,diff)['ci95']
            entry[k]=stat
        output[label]=entry
        print(label,entry['n'],{k:round(v,7) for k,v in vals.items()},'equal',entry['equal_history'],flush=True)
    for split in ['test','official_test']:
        p,ctx,c=[load(split,k) for k in ('ptr','ctx','cand')]
        w=np.diff(p)
        cold=cold_rows(c,p,15)
        sizes={k:int(m.sum()) for k,m in [('total',w>0),('cold',cold),('long',w>40),('cold_long',cold&(w>40)),
                                         ('cold_3_10',cold&(w>2)&(w<=10)),('pair',w==2),('history20',ctx[:,3]>=20)]}
        print(split,sizes,flush=True)
        output[split]=sizes
    (V12/'v9_v12_diagnosis.json').write_text(json.dumps(output,indent=2))

if __name__=='__main__':diagnose()
