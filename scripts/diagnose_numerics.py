"""Inspect saved-best weights on the failure-position batches, without updates."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from attrdict import AttrDict
from src.common import set_seed
from src.dataset import newsArchiveDataset, MindDataset
from src.fast_dataset import FastMINDloader
from src.main_model import IP2
from src.model_layers import AdditiveAttention
from src.numerics import checked_optimizer_step
from src.optimizer import build_optimizer


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--updates', action='store_true', help='Test fresh optimizer updates on a disposable model')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = AttrDict(yaml.safe_load(Path('outputs/mind_large_bert_fast/seed42/resolved_config.yaml').read_text()))
    config.device = torch.device('cuda:0')
    set_seed(config.seed)
    print('Loaded attention implementation:', flush=True)
    import inspect
    print(inspect.getsource(AdditiveAttention.forward), flush=True)
    news = newsArchiveDataset(config)
    config.emb_size = news.emb_size
    data = MindDataset(config, 'train', news)
    loader = FastMINDloader(data, config, shuffle=True)
    # Match five epoch permutations of the original Python RNG. This recreates
    # data order only; the lost model/optimizer/dropout state cannot be recreated.
    for _ in range(5):
        iter(loader)
    loader.position = 1576 * config.batch_size
    model = IP2(config).to(config.device)
    model.load_state_dict(torch.load(Path(config.model_dir) / 'downstream-best.pth',
                                    map_location=config.device, weights_only=True))
    model.train()
    model._freeze_partial_bert()
    if args.updates:
        config.warmup_proportion = 0
        config.lr_schedule = 'constant'
        optimizer, _ = build_optimizer(model, args.steps, config)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
    observations = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, AdditiveAttention):
            observations[name] = dict(min_logit=float('inf'), max_logit=-float('inf'),
                                      nonfinite_exp_elements=0, nonfinite_exp_sums=0)
            def hook(module, inputs, output, name=name):
                item = observations[name]
                item['min_logit'] = min(item['min_logit'], float(output.min()))
                item['max_logit'] = max(item['max_logit'], float(output.max()))
                exp = output.exp()
                item['nonfinite_exp_elements'] += int((~torch.isfinite(exp)).sum())
                item['nonfinite_exp_sums'] += int((~torch.isfinite(exp.sum(dim=1))).sum())
            handles.append(module.att_fc2.register_forward_hook(hook))
    losses, gradient_norms = [], []
    with (nullcontext() if args.updates else torch.inference_mode()):
        for step in range(args.steps):
            batch = next(loader)
            if args.updates:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(batch)
                loss = torch.nn.functional.cross_entropy(prediction, batch[-1])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite diagnostic loss')
            if args.updates:
                loss.backward()
                norm = checked_optimizer_step(model, optimizer, scaler)
                gradient_norms.append(float(norm))
            losses.append(float(loss))
            print('batch', 1576 + step, 'loss', losses[-1], flush=True)
    report = dict(checkpoint='end-of-epoch-4-best', parameter_updates=args.updates,
                  exact_failure_replay=False, losses=losses, gradient_norms=gradient_norms,
                  attention=observations)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
