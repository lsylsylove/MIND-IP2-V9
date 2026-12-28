"""Article relation tables for the reader-interest experiment."""
from pathlib import Path
import json,sys,re
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_mind import OUT,ROOT as DATA
from scripts.events_v23 import load,digest
V25=OUT.parent/'v25'
STORE=DATA.parents[1]/'cache_v25'
def build():
    STORE.mkdir(parents=True,exist_ok=True)
    n=len(np.load(OUT/'meta.npy'))
    title=['']*n
    body=['']*n
    entity=['']*n
    hashes={}
    for split in ('train','test','official_test'):
        path=DATA/split/'news.tsv'
        hashes[split]=digest(path)
        for line in path.open(encoding='utf-8'):
            key,_,_,name,abstract,_,te,ae=line.rstrip('\r\n').split('\t')
            i=int(key[1:])
            if title[i]:continue
            title[i]=name
            body[i]=name+' '+abstract
            ent=[s['WikidataId'] for text in (te,ae) for s in json.loads(text or '[]') if s.get('WikidataId')]
            entity[i]=' '.join(ent)
    keep=load('train','ctx')[:,2]//86400<=11
    refs=np.unique(np.r_[load('train','hist')[keep].ravel(),load('train','cand')[np.repeat(keep,np.diff(load('train','ptr')))]])
    refs=refs[refs>0]
    print('Article records',n,'IDF fit',len(refs),flush=True)
    for key,entries in [('title',title),('body',body),('entity',entity)]:
        hv=HashingVectorizer(n_features=2**21,ngram_range=(1,2) if key=='title' else (1,1),
            alternate_sign=False,stop_words='english' if key!='entity' else None,norm=None,dtype=np.float32)
        x=hv.transform(entries).tocsr()
        # Ignore common words with document frequency above 3% among early articles.
        df=np.bincount(x[refs].indices,minlength=x.shape[1])
        x.data[df[x.indices]>.03*len(refs)]=0
        x.eliminate_zeros()
        tf=TfidfTransformer(sublinear_tf=True).fit(x[refs])
        x=tf.transform(x).tocsr()
        dest=STORE/f'{key}.npz'
        sparse.save_npz(dest,x,compressed=False)
        print(key,x.nnz,flush=True)
        hashes[key]=digest(dest)
    (V25/'lexical.json').write_text(json.dumps(dict(code=digest(Path(__file__)),sha=hashes),indent=2))
if __name__=='__main__':build()
