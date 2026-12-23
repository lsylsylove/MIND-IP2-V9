"""Frozen BGE article embeddings from public title and abstract fields only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from cache_mind import ROOT,OUT
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.sdpa import enable_bert_sdpa


@torch.inference_mode()
def encode(args):
    model=AutoModel.from_pretrained(args.encoder,local_files_only=True).eval().to('cuda',dtype=torch.bfloat16)
    enable_bert_sdpa(model)
    tokenizer=AutoTokenizer.from_pretrained(args.encoder,local_files_only=True)
    rows={}
    for s in ['train','test','official_test']:
        with (args.root/s/'news.tsv').open() as f:
            for line in f:
                nid,_,_,title,abstract,*_=line.split('\t')
                rows.setdefault(int(nid[1:]),title+' '+abstract)
    ids=sorted(rows,key=lambda i:len(rows[i]))
    vectors=np.zeros((max(ids)+1,model.config.hidden_size),dtype=np.float16)
    for start in range(0,len(ids),args.batch):
        ix=ids[start:start+args.batch]
        tokens=tokenizer([rows[i] for i in ix],max_length=96,truncation=True,padding=True,
                         pad_to_multiple_of=8,return_tensors='pt').to('cuda')
        values=F.normalize(model(**tokens).last_hidden_state[:,0].float(),dim=1)
        vectors[ix]=values.cpu().numpy()
        if start%(args.batch*32)==0:
            print(start,len(ids),flush=True)
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors[ids].astype('f'),axis=-1)<.99).any():
        raise FloatingPointError('Invalid article representation')
    np.save(args.cache/'bge.npy',vectors)
    print('Done',vectors.shape)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--encoder',type=Path,default=ROOT.parents[1]/'models/bge-large-en-v1.5')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--cache',type=Path,default=OUT)
    p.add_argument('--batch',type=int,default=512)
    encode(p.parse_args())
