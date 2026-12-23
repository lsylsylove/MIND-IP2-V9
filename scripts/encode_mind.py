"""Cache two frozen spaces: IP2 and a general-purpose title + abstract encoder."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from attrdict import AttrDict
from transformers import AutoModel, AutoTokenizer
from cache_mind import ROOT, OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.main_model import IP2
from src.sdpa import enable_bert_sdpa


def load_ip2(run, root, device):
    cfg = AttrDict(yaml.safe_load((run/'resolved_config.yaml').read_text()))
    cfg.device = torch.device(device)
    cfg.enable_gpu = cfg.device.type == 'cuda'
    maps = []
    for key in ['cat2id', 'subcat2id', 'ent2id']:
        with (root/'train'/f'{key}.pkl').open('rb') as handle:
            maps.append(pickle.load(handle))
    cfg.emb_size = 1 + sum(map(len, maps))
    model = IP2(cfg).to(device).eval()
    path = run/'model/downstream-best.pth'
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return model, maps, hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def encode(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    model, (cats, subs, ents), digest = load_ip2(args.run, args.root, args.device)
    tokenizer = AutoTokenizer.from_pretrained(model.config.bert_path)
    plm = AutoModel.from_pretrained(args.encoder).eval().to(args.device)
    enable_bert_sdpa(plm)
    tok = AutoTokenizer.from_pretrained(args.encoder)
    rows = {}
    for split in ['train','test','official_test']:
        for line in (args.root/split/'news.tsv').open():
            nid, cat, sub, title, desc, _, ent, _ = line.rstrip('\r\n').split('\t')
            idx = int(nid[1:])
            if idx in rows:
                continue
            tags = [cats.get(cat,0), subs.get(sub,0)]
            tags.extend(ents[e['WikidataId']] for e in json.loads(ent or '[]') if e['WikidataId'] in ents)
            rows[idx] = (title, desc, tags)
    size = max(rows)+1
    ip2 = np.zeros((size, model.config.news_dim*2), np.float16)
    semantic = np.zeros((size, plm.config.hidden_size), np.float16)
    meta = np.zeros((size,5), np.int32)
    ids = sorted(rows, key=lambda i: len(rows[i][0])+len(rows[i][1]))
    print('Encoding', len(ids), 'unique articles', flush=True)
    for i in range(0,len(ids),args.batch):
        batch = ids[i:i+args.batch]
        titles, abstracts, tags = zip(*(rows[idx] for idx in batch))
        meta[batch] = [[*t[:2], len(a), len(b), len(t)-2] for a,b,t in zip(titles,abstracts,tags)]
        ei = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in tags], batch_first=True).to(args.device)
        missing = ~ei.bool().any(1)
        ei[missing,0] = 1
        inp = tokenizer(list(titles),padding='max_length',truncation=True,
                        max_length=model.config.num_words_title,return_tensors='pt').to(args.device)
        data = tok(list(titles), list(abstracts),padding=True,truncation='longest_first',
                   max_length=96, pad_to_multiple_of=8, return_tensors='pt').to(args.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
            text, entity = model.news_encoder((inp.input_ids,inp.attention_mask,ei,None),mode='downstream')
            entity[missing] = 0
            vec = plm(**data).last_hidden_state.float()
        ip2[batch] = torch.cat([text,entity],1).float().cpu().numpy()
        semantic[batch] = F.normalize((vec*data.attention_mask.unsqueeze(-1)).sum(1),dim=-1).cpu().numpy()
        if i % (args.batch*40) == 0:
            print(i, flush=True)
    for name, value in [('ip2',ip2),('semantic',semantic),('meta',meta)]:
        if not np.isfinite(value).all():
            raise FloatingPointError(name)
        np.save(out/f'{name}.npy', value)
    report = dict(ip2_sha256=digest,run=str(args.run.resolve()), encoder=str(args.encoder),
                  n_articles=len(ids), size=size)
    (out/'articles.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--run',type=Path,default=Path('outputs/mind_large_competition/seed42'))
    p.add_argument('--encoder',default=str(Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=512)
    encode(p.parse_args())
