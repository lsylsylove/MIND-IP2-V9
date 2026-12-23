"""Compare execution settings on fixed real training batches (no dataset metrics)."""
import argparse
from pathlib import Path
import sys
import time
import json
import statistics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from attrdict import AttrDict
from src.common import set_seed
from src.dataset import newsArchiveDataset, MindDataset, MINDloader
from src.main_model import IP2
from src.optimizer import build_optimizer
from src.fast_dataset import FastMINDloader

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='config.paper_mind_large.yaml')
parser.add_argument('--chunk-size', type=int, default=None)
parser.add_argument('--steps', type=int, default=25)
parser.add_argument('--warmup', type=int, default=5)
parser.add_argument('--output', required=True)
parser.add_argument('--profile', action='store_true')
parser.add_argument('--fast', action='store_true')
parser.add_argument('--sdpa', action='store_true')
args = parser.parse_args()
torch.set_num_threads(8)
config = AttrDict(yaml.safe_load(open(args.config)))
config.update(device=torch.device('cuda:0'), pooler_type='attention', predict_type='cross')
if args.chunk_size:
    config.chunk_size = args.chunk_size
if args.fast:
    config.gpu_news_cache = True
    config.vectorized_history = True
if args.sdpa:
    config.bert_sdpa = True
set_seed(config.seed)
news = newsArchiveDataset(config)
config.emb_size = news.emb_size
data = MindDataset(config, 'train', news)
loader_class = FastMINDloader if config.get('gpu_news_cache', False) else MINDloader
loader = loader_class(data, config, shuffle=True)
model = IP2(config).cuda()
model.load_state_dict({**model.state_dict(), **{
    'news_encoder.' + k: v for k, v in torch.load(
        Path(config.model_dir) / 'pre-best.pth', map_location='cuda', weights_only=True).items()}})
model._freeze_partial_bert()
model.train()
optimizer, _ = build_optimizer(model, 1000, config)
iterator = iter(loader)
times = []
torch.cuda.reset_peak_memory_stats()
for step in range(args.steps + args.warmup):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    ds = next(iterator)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        scores = model(ds)
        loss = torch.nn.functional.cross_entropy(scores, ds[-1])
    torch.cuda.synchronize()
    forwarded = time.perf_counter()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    end = time.perf_counter()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite benchmark loss')
    if step >= args.warmup:
        times.append(dict(data=loaded-begin, forward=forwarded-loaded,
                          backward=end-forwarded, total=end-begin))
result = dict(batch_size=config.batch_size, chunk_size=config.chunk_size,
              steps=len(times), gpu_cache=config.get('gpu_news_cache', False),
              bert_sdpa=config.get('bert_sdpa', False),
              means={key: statistics.mean(t[key] for t in times) for key in times[0]},
              median_step_s=statistics.median(t['total'] for t in times),
              peak_memory_gib=torch.cuda.max_memory_allocated() / 1024**3)
result['steps_per_s'] = 1 / result['means']['total']
if args.profile:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        ds = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(ds), ds[-1])
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
    Path(args.output + '.profile.txt').write_text(
        prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=25))
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
Path(args.output).write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
