"""Reproduce selected MIND validation metrics, then write a local hidden-test archive."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_mind import ROOT as DATA
from scripts.residual_tree import ROOT,OUT,FeatureSet,extra_features,load
from scripts.select_v6 import apply_pair
from scripts.stage_submission import digest,stage,MIND_TEST
from scripts.evaluate_rankings import evaluate
from src.rank_writer import write_hidden_ranks
from src.submission import pack_prediction


def code_hash():
    h=hashlib.sha256()
    for name in ['scripts/export_v6.py','src/rank_writer.py','scripts/fast_tree.py','src/tree_score.cu','scripts/residual_tree.py','scripts/transition_features.py',
                 'scripts/pair_revisit.py','scripts/pair_interest.py','scripts/pair_route.py',
                 'src/revisit.cpp','src/omission.cpp','src/transition.cpp','src/estimated_interest.cpp',
                 'scripts/fit_transitions.py','scripts/aggregate_transitions.py','scripts/cache_ranker.py',
                 'src/context_ranker.py','src/slates.py']:
        h.update(name.encode())
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def get_scores(run,split,info):
    run=Path(run)
    tmp=ROOT/'logits'/f'{run.name}_{split}.npy'
    report=json.loads(tmp.with_suffix('.json').read_text())
    if not (report['run']==str(run) and report['split']==split and digest(tmp)==report['sha256']
            and digest(run/'best.pth')==info['checkpoint_sha256']==report['checkpoint_sha256']
            and digest(run/'config.json')==info['config_sha256']==report['config_sha256']):
        raise ValueError(f'Changed logits or neural source: {run}')
    z=np.load(tmp,mmap_mode='r')
    if split=='test':
        if digest(run/'dev.npy')!=info['dev_sha256'] or not np.allclose(z,np.load(run/'dev.npy'),rtol=1e-5,atol=1e-5):
            raise ValueError('V6 development logits changed')
    return z


def corrected_scores(sel,split,folder):
    import lightgbm as lgb
    info=sel['models']
    base=sum(w*get_scores(k,split,info[k]) for k,w in sel['base'].items())
    frac=sel['fraction']
    scores=(1-frac)*base
    if frac:
        run=str(OUT.parent/'fusion_revisit_v6')
        scores+=frac*get_scores(run,split,info[run])
    ptr=load(split,'ptr')
    w=np.diff(ptr)
    keep=w>2
    rows=np.flatnonzero(keep)
    flags=np.repeat(keep,w)
    adjust=np.zeros(flags.sum(),np.float32)
    bundle=[]
    extras={}
    for name,weight in sel['trees'].items():
        run=ROOT/name
        config=run/'run.json'
        path=run/'model.txt'
        check=info[str(run)]
        if digest(config)!=check['config_sha256'] or digest(path)!=check['checkpoint_sha256']:
            raise ValueError('Changed correction model')
        options=json.loads(config.read_text())['args']
        if options.get('estimated'):
            prior=ROOT/'structural'
            if (digest(prior/'model.txt')!=info[str(prior)]['checkpoint_sha256']
                or digest(prior/'report.json')!=info[str(prior)]['config_sha256']):
                raise ValueError('Changed prior model')
        model=lgb.Booster(model_file=str(path))
        if not options['robust']:
            raise ValueError('Expected the V6 robust feature layout')
        extras.update(extra_features(split,options))
        bundle.append((name,weight,model))
    from scripts.fast_tree import TreeScorer
    data=FeatureSet(split,base,extras=extras,robust=True)
    scorer=None
    predictions=np.empty((len(bundle),len(adjust)),np.float32)
    start=0
    for i in range(0,len(rows),12000):
        r=rows[i:i+12000]
        widths=w[r]
        local=np.r_[0,widths.cumsum()]
        idx=np.repeat(ptr[r]-local[:-1],widths)+np.arange(local[-1])
        x,names=data.take(idx,np.repeat(r,widths))
        if scorer is None:
            scorer=TreeScorer([m for _,_,m in bundle],names)
        end=start+len(idx)
        predictions[:,start:end]=scorer(x)
        start=end
        del x
        if i%120000==0:
            print('Tree candidates',start,'/',len(adjust),flush=True)
    if start!=len(adjust):
        raise ValueError('Incomplete corrections')
    for (name,weight,_),z in zip(bundle,predictions):
        run=ROOT/name
        if split=='test':
            if digest(run/'dev_delta.npy')!=info[str(run)]['dev_sha256']:
                raise ValueError('Changed dev correction')
            np.testing.assert_array_equal(z,np.load(run/'dev_delta.npy'))
        np.save(folder/(name+'_delta.npy'),z)
        adjust+=weight*z
    scores[flags]+=adjust
    with np.load(ROOT/f'pair_{split}.npz') as pairs:
        pos=pairs['pos']
        if not np.array_equal(np.sort(pos,axis=1),ptr[:-1][w==2,None]+np.arange(2)):
            raise ValueError('Mismatched two-item positions')
        apply_pair(scores,pairs)
        route=dict(method='past_pair_returns_1800_prior10',code_sha256=code_hash(),
                   rows=len(pos),replaced=int((pairs['score']!=0).sum()),
                   with_returns=int((pairs['count']>0).sum()))
    if len(scores)!=ptr[-1] or not np.isfinite(scores).all():
        raise ValueError('Invalid output coverage')
    np.save(folder/'scores.npy',scores)
    return scores,route


def check_dev(report,sel):
    if report['dev']['impressions']!=376471 or report['dev']['invalid_auc_impressions'] or report['dev']['auc']<=.7855662436486561:
        raise ValueError('Incomplete or weaker validation')
    for k in ['auc','mrr','ndcg5','ndcg10']:
        if abs(report['dev'][k]-sel[k])>1e-7:
            raise ValueError(f'Selected {k} did not reproduce')


def export(run,split):
    sel=json.loads((run/'selection.json').read_text())
    signature=digest(run/'selection.json')
    if split=='official_test':
        dev=json.loads((run/'recheck/report.json').read_text())
        check_dev(dev,sel)
        if dev['selection_sha256']!=signature or dev['pair_route']['code_sha256']!=code_hash():
            raise ValueError('Changed selection or code')
    dest=run/('recheck' if split=='test' else 'official_test')
    dest.mkdir(exist_ok=False)
    scores,route=corrected_scores(sel,split,dest)
    src=DATA/split/'behaviors.tsv'
    txt=dest/'prediction.txt'
    report=dict(split=split,impressions=len(load(split,'ctx')),candidates=len(scores),
                selection_sha256=signature,models=sel['models'],pair_route=route,
                behavior_sha256=digest(src),official_score=None)
    if split=='official_test' and (report['behavior_sha256'],report['impressions'],report['candidates'])!=MIND_TEST:
        raise ValueError('Unexpected MIND test version')
    print('Writing and checking',split,flush=True)
    write_hidden_ranks(OUT/split,src,scores,txt,labeled=(split=='test'))
    report['prediction_sha256']=digest(txt)
    if split=='test':
        report['dev']=evaluate(txt,src,dest/'metrics.json')['groups']['all']
        check_dev(report,sel)
    else:
        pack_prediction(txt,dest/'prediction.zip')
        report['submission_sha256']=digest(dest/'prediction.zip')
    if digest(run/'selection.json')!=signature or code_hash()!=route['code_sha256']:
        raise ValueError('Configuration changed during export')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if split=='official_test':
        stage(run/'recheck',dest,Path('output/v6'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['test','official_test'])
    p.add_argument('--run',type=Path,default=OUT.parent/'v6_selected')
    export(**vars(p.parse_args()))
