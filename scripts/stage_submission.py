"""Copy a verified MIND test ZIP to a local directory, without overwriting an earlier delivery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

MIND_TEST = ('709201b4ecc24e5073d694ab65e9552a9eb5e7d3b08067b90633b5d8b68534df',2370727,93115001)


def digest(file):
    h=hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def stage(dev_dir,test_dir,out):
    dev,test=[json.loads((d/'report.json').read_text()) for d in [dev_dir,test_dir]]
    if dev['split']!='test' or dev['dev']['impressions']!=376471 or dev['dev']['invalid_auc_impressions']!=0:
        raise ValueError('Incomplete dev evaluation')
    if test['split']!='official_test' or (test['behavior_sha256'],test['impressions'],test['candidates'])!=MIND_TEST:
        raise ValueError('Wrong hidden test version or coverage')
    if dev['models'].keys()!=test['models'].keys():
        raise ValueError('Different model set')
    for key,row in dev['models'].items():
        other=test['models'][key]
        attrs=['weight','source'] if key=='ip2' else ['weight','checkpoint_sha256','config_sha256']
        if any(row[name]!=other[name] for name in attrs):
            raise ValueError(f'Model or weight mismatch for {key}')
    for k in ['method','code_sha256']:
        if dev.get('pair_route',{}).get(k)!=test.get('pair_route',{}).get(k):
            raise ValueError('Pair route mismatch')
    source=test_dir/'prediction.zip'
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        copy=Path(temp)/'prediction.zip'
        shutil.copyfile(source,copy)
        if digest(copy)!=test['submission_sha256']:
            raise ValueError('Copy checksum mismatch')
        with zipfile.ZipFile(copy) as z:
            if z.namelist()!=['prediction.txt']:
                raise ValueError('Expected only prediction.txt in ZIP root')
            h=hashlib.sha256()
            n=0
            with z.open('prediction.txt') as f:
                for block in iter(lambda:f.read(2**20),b''):
                    h.update(block)
                    n+=block.count(b'\n')
            if n!=test['impressions'] or h.hexdigest()!=test['prediction_sha256']:
                raise ValueError('ZIP content differs from validated ranks')
        report={**test,'local_dev':dev['dev'],'local_dev_report':str((dev_dir/'report.json').resolve()),
                'size_bytes':copy.stat().st_size,'upload_performed':False}
        info=Path(temp)/'prediction.json'
        info.write_text(json.dumps(report,indent=2)+'\n')
        # Publish only complete files. An existing user submission is never replaced.
        for f in [info,copy]:
            dest=out/f.name
            if dest.exists() and digest(dest)!=digest(f):
                raise FileExistsError(dest)
        for f in [info,copy]:
            if not (out/f.name).exists():
                os.link(f,out/f.name)
        print((out/copy.name).resolve(),report['submission_sha256'],n,dev['dev']['auc'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',type=Path,required=True)
    p.add_argument('--test',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('output'))
    a=p.parse_args()
    stage(a.dev,a.test,a.out)
