"""Estimate whether choice profiling benefits from correct reader identities."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fit_style_v27 import predict,V27
from scripts.compare_v27 import control,metrics,change,SCALES

def check():
    data={}
    for day in [14,15]:
        ctx,p,y,w,cold,z=control(day)
        shuffled = predict(day,shuffle=True)
        real = np.load(V27/f'pred_{day}.npy',mmap_mode='r')
        out=[]
        use = np.repeat(w>2,w)
        base = metrics(p,y,z)[:,0]
        for j in range(6):
            v = []
            for x in [real,shuffled]:
                tmp=z.copy()
                tmp[use]+=.5*x[:,j]
                v.append(metrics(p,y,tmp)[:,0])
            entry=dict(column=j,real=float((v[0]-base).mean()),shuffled=float((v[1]-base).mean()),
                       paired=change(ctx[:,1],v[0]-v[1]))
            out.append(entry)
            print(day,j,entry['real'],entry['shuffled'],entry['paired']['ci95'],flush=True)
        data[str(day)]=out
    (V27/'shuffle.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':check()
