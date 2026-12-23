> 历史研究记录。本文提及的权重、缓存、日志和提交文件均未随公开代码分发。先阅读根目录 README.md 完成路径迁移及数据准备。

# IP2 MIND-large reproduction

## Current throughput configuration

The active optimized run uses `config.throughput_mind_large.yaml`, stored in
`outputs/mind_large_bert_fast/seed42`. Start it with:

```bash
bash scripts/run_mind_large.sh config.throughput_mind_large.yaml
```

It keeps batch size 64, four negatives, BERT layers/freezing, losses, learning
rates, history filtering, seed and the 15-epoch downstream budget. It reuses the
completed two-epoch encoder checkpoint in
`outputs/mind_large_bert/seed42/model/pre-best.pth`. The initial unoptimized
downstream run was stopped at batch 712 of its first epoch; that unsaved
partial epoch is restarted. This is not an exact mid-epoch optimizer resume.

Execution changes: news token/entity features are shared on the GPU; the loader
advances a cursor instead of copying the remaining multi-million-row permutation
after each batch; history padding uses vectorized index-copy; history encoding
chunks grow from 768 to 4096; BERT uses PyTorch scaled-dot-product attention with
the same weights, mask, scaling and dropout probability. These switches remain
optional. Kernel/chunk changes can change floating-point rounding and dropout
RNG consumption; bit-for-bit trajectories and identical final scores are not
claimed. Tensor, deterministic forward/gradient, and full pipeline checks cover
the optimized execution paths.

Measured on the same 25 real training batches after five warmup steps, batch 64,
BF16 and the same pretrained encoder, with no competing GPU computation:

| Execution | Data preparation (s/step) | Total (s/step) | Steps/s |
| --- | ---: | ---: | ---: |
| Original synchronous loader, chunk 768 | 0.1986 | 0.4164 | 2.40 |
| Shared GPU features, vectorized history, chunk 4096 | 0.0020 | 0.1956 | 5.11 |
| Above plus BERT SDPA | 0.0020 | 0.1821 | 5.49 |

Raw measurements are in `outputs/throughput/*.json`. The benchmark pauses the
original training process; it still holds memory but performs no computation.
The reported memory values are allocations of the benchmark process only.
These measurements establish throughput, not recommendation quality.

This checkout starts from upstream commit `15b5f6c`. Environment: conda `ip2`,
Python 3.10, PyTorch 2.8.0+cu128, Transformers 4.30.2. The GPU is an NVIDIA RTX
PRO 6000 Blackwell. See each run's `environment.txt` and `resolved_config.yaml`.

## Prepare and run

```bash
cd /opt/mind-ip2-project
bash scripts/prepare_mind_large.sh
bash scripts/run_mind_large.sh
```

Data: `/opt/mind-ip2-storage/data/MIND_large`.
BERT: `/opt/mind-ip2-storage/models/bert-base-uncased`.
Run artifacts: `outputs/mind_large_bert/seed42`.
The preparation script retains ZIPs and SHA256 checksums. Its source is the
Recommenders team's Hugging Face MIND mirror, pinned at revision
`2115068f457b577f93a268fffe22373e45727d89`. The upstream Azure URLs failed during
setup. MIND remains subject to the Microsoft Research License Terms linked at
https://msnews.github.io/.

The script's `test/` directory contains the **official development split**.
This run selects its checkpoint by development AUC. `evaluation.json` is a
re-evaluation of the selected checkpoint on that same development split, not an
independent hidden-test score. No official test labels or submissions are used.

## Configuration and relation to the paper

Paper: https://arxiv.org/abs/2507.13622, Sections 5.1 and Table 2.
The published MIND-large row is AUC 0.7206, MRR 0.3596, nDCG@5 0.4009,
nDCG@10 0.4635. These are reference numbers, not results of this checkout. The
paper's exact MIND-large split protocol is not sufficiently explicit to assert
that a local development score is a directly matching hidden-test result.

`config.paper_mind_large.yaml` changes the upstream defaults to BERT-base-uncased
with 12 layers, a minimum history length of five, and linear decay with 10%
warmup. Backbone LR is 1e-5 and new modules use 1e-4 in both stages. Contrastive
pretraining uses two epochs, batch size 128 and temperature 0.1; downstream
training uses batch size 64 and four negatives per clicked article.
The paper's title attention output feeds the residual/normalization and additive
pooling (Equations 4–6). Upstream computes that output but pools the original
BERT hidden states instead, leaving the extra attention and normalization with
no loss gradient. `pool_attention_output: true` connects the documented path;
setting it to false preserves upstream's pooling behavior. The paper profile
enables this correction; it is a material, explicitly recorded model difference.

Remaining implementation choices from upstream, not fully specified in the
paper: eight frozen BERT layers; 15 downstream epochs; maximum tokenizer length
21 including special tokens (the paper describes 20 *words*); normalization of
the contrastive-loss weights (3,2,2) to sum to one. The source also uses
category/subcategory prefixes in the entity stream instead of the single
dedicated `[ent]` prefix described in the paper; this is retained.
BF16 is used for GPU compute, with float32 contrastive losses and attention softmax. This is a documented
starting configuration, not a claim of exact reproduction. Only seed 42 is
started by the launcher; a multi-seed mean has not been established.

## Repairs and scaling changes

- Generate entity/category mappings on first use; keep ids disjoint and category
  ordering deterministic. Cache metadata detects source/config changes.
- Honor `data_dir` throughout; apply the configured minimum history length.
- Replace impression-level duplicated text caches with references to a shared
  tokenized news archive. Evaluation encodes each unique article once.
- Save the best downstream checkpoint by development AUC, plus last-epoch
  weights; standalone evaluation loads trained weights. Pretraining is not
  repeated in test mode. Create checkpoint directories automatically.
- Use the lower learning rate only for the pretrained backbone, not for the
  newly initialized pooling module whose name happens to contain `bert`.
- Use numerically stable attention normalization and a consistent AMP dtype;
  handle a batch containing a single candidate without losing its dimension.
- Write epoch metrics, evaluation counts, checkpoint paths, source snapshot,
  package versions, console log and exit code. Undefined-AUC impressions are
  excluded as in upstream and their number is explicitly recorded.

## Verify and inspect

```bash
python -m unittest discover -s tests -v
tail -f outputs/mind_large_bert/seed42/console.log
cat outputs/mind_large_bert/seed42/best_metrics.json
```

The regression tests create a local randomly initialized tiny BERT and synthetic
impressions. They check fresh preprocessing, disjoint entity/category ids,
configuration-driven cache invalidation, impression/label preservation, GPU BF16
pretraining and recommendation training when CUDA is available, checkpoint
reload, explicit invalid-AUC counts, and agreement between cached evaluation and
the original per-impression encoding path in FP32. Synthetic metrics are only
regression evidence and never serve as paper-quality results.

To re-evaluate trained weights without rerunning training:

```bash
python main.py \
  --config config.paper_mind_large.yaml --mode test --pretrain false
```

The launcher prevents simultaneous runs in the same directory and refuses to
overwrite an existing trained best checkpoint. A new experiment needs separate
`model_dir` and `run_dir` values. It does not resume optimizer state mid-epoch.

## Official hidden-test submission

The training run evaluates official **dev** (locally named `test`) and selects
`downstream-best.pth` by dev AUC. Its local metrics are not official test scores.
`scripts/prepare_official_test.sh` downloads the separate unlabeled test archive
from the pinned public Recommenders/MIND mirror into `data/MIND_large/official_test`.

After training finishes, generate a submission with:

```bash
python scripts/export_official_test.py
```

The default output is `outputs/mind_large_bert_fast/seed42/official_test/prediction.zip`.
It contains only `prediction.txt`, with original impression IDs and ranks 1..N
in original candidate order (rank 1 is highest). Every impression is retained,
including empty or fewer-than-five histories. Empty histories use a zero user
vector, so tied scores retain original candidate order. Unknown entities are
omitted; unknown categories/subcategories use padding id zero. An entirely
unknown entity prefix produces a zero entity representation. These are explicit
fallbacks for cases excluded from the current training/dev preprocessing.
The trained vocabulary is frozen. The exporter checks full impression coverage,
IDs, rank permutations, finite scores and ZIP integrity; its JSON report records
checkpoint, config, input, vocabulary and prediction hashes. It refuses to overwrite
an existing submission. Synthetic CPU tests validate export behavior, not quality.

`bash scripts/export_after_training.sh` waits on the training launcher's lock and
exports only after a successful training exit, using the final best-dev checkpoint.
It does not upload anything. Log in to the [official competition scoring page](https://codalab.lisn.upsaclay.fr/competitions/420)
and submit the ZIP in the **Official Test** phase to obtain hidden-label metrics.
Website account permissions and successful server scoring require an actual login
and submission; local validation cannot establish either.

## Numerical failure after epoch 4

The original throughput run stopped at zero-based epoch 4, batch 1576 with a
nonfinite loss. Epoch 4's saved best checkpoint remains finite (dev AUC
0.7132859449965071). The failed in-memory state was not captured, so the exact
first nonfinite operation cannot be reconstructed. A no-update BF16 probe of
eight batches starting at the reconstructed failure data position, using the
saved epoch-4 weights rather than the lost failure weights, observed entity-user
pooling logits as high as 81.0. This approaches the explicit exponential/sum
overflow range, but did not itself reproduce the crash.

Attention now uses stable FP32 softmax/pooling, including fully masked rows with
finite backward gradients. Updates unscale and check the gradient norm, clip to
`max_grad_norm` (default 1.0), and refuse nonfinite gradients before the optimizer
can contaminate weights. Loss/gradient failures save JSON diagnostics and a
CPU batch/model snapshot under `numerical_failures/`. These changes do not recover
the lost optimizer state; saved model weights support a fresh optimizer warm start,
not exact continuation. The already running epoch-4 official export uses its own
frozen checkpoint and the previously imported implementation.

Validation: 13 CPU regression tests passed, including large-logit BF16 attention,
fully masked forward/backward, invalid-gradient update refusal and warm-start
checkpoint preservation. A disposable model loaded from the real epoch-4 best
checkpoint completed 25 BF16 training updates on full MIND batches with finite
losses (0.9563--1.3564) and finite pre-clipping gradient norms (2.4978--3.4977).
This is a short stability check, not proof that the entire remaining run converges.

`config.recovery_mind_large.yaml` prepares a weight-only warm start into a new
`outputs/mind_large_bert_stable/seed42` directory, retaining the inherited best
checkpoint and its AUC threshold. Epoch numbering starts at 5/15, but the optimizer,
learning-rate warmup/decay and random states restart for the remaining 11 epochs.
It is not exact training resumption. To launch it explicitly:

```bash
bash scripts/run_mind_large.sh config.recovery_mind_large.yaml
```

## Epoch-10 official score and full-dev audit

The user reported official test AUC 0.7011, MRR 0.3501, nDCG@5 0.3837 and
nDCG@10 0.4406, and confirmed these came from the epoch-10 submission (dev AUC
0.7183297838207103). The source is the user's website result, not an authenticated
server response retrieved by this code. `official_score.json` records its
checkpoint and submission hashes.

The same frozen weights were re-exported on all 376,471 labeled dev impressions,
then scored from the submission-format ranks. Full-dev AUC is 0.7053440632,
MRR 0.3483930017, nDCG@5 0.3871663506 and nDCG@10 0.4505404205.
The history>=5 cohort reproduces the training metric closely: rank-based AUC
0.7183459447 versus raw-score AUC 0.7183297838. Empty histories (11,270) have AUC
0.5027489427; 1--4 histories (41,454) have AUC 0.6588811621.

Filtering excludes 14.00% of dev but only 7.87% of official test, so the filtering
penalty observed on dev cannot by itself be claimed to explain the official gap.
Test labels are hidden; differences in within-cohort distributions remain
unmeasured. Reports reside under
`outputs/mind_large_bert_stable/seed42/official_test_epoch10/full_dev_audit/` and
`evaluation_comparison.json` in its parent directory. The audit uses the same
export path as the actual submission. The rank-metric implementation is checked
against the existing sklearn/NumPy reference over random rank permutations.

## Competition adaptation from epoch 10

`config.competition_mind_large.yaml` warm-starts from the frozen epoch-10
checkpoint, with a fresh optimizer/scheduler. It trains epochs 11--13 with backbone
LR 2e-6, head LR 2e-5, 3% warmup and gradient norm limit 1.0. BERT freezing,
batch size 64, four negatives and model architecture remain as before.
Training now retains nonempty histories of length 1--4. For 15% of training
examples whose histories have at least five items, the fast loader retains a
random suffix of length 1--4. This augmentation is reproducible per epoch.
Behavior caches are isolated under the new run; original preprocessing files
are preserved. Empty histories are evaluated using a separate CTR prior rather
than being fed as zero-gradient training examples.

Full-dev evaluation retains all 376,471 impressions and uses submission-rank
metrics; it logs history cohorts and uses full-dev AUC for selection. The initial
weights are evaluated under the same protocol before training, and kept as the
best unless training improves them. Two epochs without improvement stop the run.
Small-fixture checks compare the trainer's full-dev metrics to the independent
submission export/scoring path, including all-empty-history batches.

The cold-user prior is a hierarchy of smoothed global, category, subcategory and
article CTR. Exposure/click counts use only raw training behaviors. Article
smoothing strengths 20, 100 and 500 were compared on dev cold users; strength 20
was selected by full-dev AUC. Other histories retain IP2 predictions. On this
same dev selection set, applying this prior to epoch-10 predictions increases
full-dev AUC from 0.7053440632 to 0.7089339685, MRR from 0.3483930017 to
0.3500814343, nDCG@5 from 0.3871663506 to 0.3895027005 and nDCG@10 from
0.4505404205 to 0.4528734794. Empty-history AUC increases from 0.5027489427 to
0.6226686595. These are dev results, not a new official test score; the
official test has a different cold-user proportion and later news.

```bash
bash scripts/run_mind_large.sh config.competition_mind_large.yaml
```

New artifacts reside in `outputs/mind_large_competition/seed42`; prior counts
and validation are in `outputs/competition_adaptation`. Export the trained
configuration with `scripts/export_official_test.py --config
outputs/mind_large_competition/seed42/resolved_config.yaml --output-dir NEW_DIR`.
The exported ranking applies the same configured prior only to empty histories.


## Full-impression experiments on S2

The local directory `test` contains labeled MIND-large dev. `official_test` contains
unlabeled competition data. Model selection uses all 376,471 dev impressions.
The metric `new_only_auc` uses only candidate articles absent from the training
impressions and omits rows without both a new positive and a new negative. Its
denominator varies with the training cutoff. Never report it as the competition score.

Run from the repository root with the ip2 environment activated. The cache needs
about 18 GiB. Regeneration requires the IP2 competition run, existing train
mappings, the raw splits, a C++17 compiler and the frozen MiniLM snapshot
`sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The commands below build a fresh
cache. Skip completed steps on S2. Keep the same article ID mapping across runs.

```bash
for split in train test official_test; do python scripts/cache_mind.py "$split"; done
python scripts/encode_mind.py
python scripts/build_exposure.py
python scripts/cache_ip2_scores.py test official_test
```

The base run uses checkpoint SHA256
`8e70276715e76a6e73f80207ebb7d57d2a803411f6a7218ed13940333aa28cf4`.
The rankers optimize every positive against all negatives within its impression.
The loss is averaged over positives and then impressions. Article features include
title, abstract, category, subcategory and optional IP2 representations. Time
features use only earlier unlabeled exposures. Events at equal timestamps cannot
see one another. Input candidate order is preserved for resolving exact ties.
The IP2 branch uses unmodified logits, including zero for empty histories.
The context branches supply the cold-start scores.

To reproduce the two epoch-2 components of the selected 0.73386431 dev blend
in separate fresh directories, run the following. Save the resulting best
weights separately from subsequent longer experiments.

```bash
bash scripts/run_context.sh semantic_e2 --epochs 2
bash scripts/run_context.sh hybrid_e2 --epochs 2 --ip2 --batch 2048 --budget 160000 --dropout .35 --history 80 --seed 137
```

The frozen components actually used on S2 are in `outputs/rerank/mix3`, alongside
`blend.json`. The weights are 0.30 for IP2 logits, 0.35 for the semantic ranker
and 0.35 for the hybrid ranker. GPU reductions can vary between retrainings.
Use the frozen checkpoints to reproduce exact rankings on the same hardware.
The following commands require fresh output directories. Export checks the raw
candidate IDs and ordering. The dev command independently evaluates the text
file against the raw labels. The last command checks matching checkpoint
digests, coverage, ZIP layout and integrity before publishing the local copy.
None of these commands contacts the competition server.

```bash
run=outputs/rerank/mix3
python scripts/export_context.py --blend "$run/blend.json" --split test --out "$run/recheck"
python scripts/export_context.py --blend "$run/blend.json" --split official_test --out "$run/official_test"
python scripts/stage_submission.py --dev "$run/recheck" --test "$run/official_test" --out output
```

The second series adds the distribution of candidate list sizes and history
lengths seen for each article in the preceding 30 minutes and six hours.
`--last-day 11` limits supervised examples to November 9–11. The other days'
unlabeled exposures still contribute to causal features. This option excludes
the IP2 branch, whose weights already saw the full training period.
`--bge` uses `BAAI/bge-large-en-v1.5` revision
`d4aa6901d3a41ba39fb536a557fa166f842b0e09` from the local models directory.

```bash
python scripts/build_exposure.py --kind audience
python scripts/encode_bge.py
bash scripts/run_context.sh temporal_v2 --epochs 5 --last-day 11 --audience --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42
bash scripts/run_context.sh hybrid_v2 --epochs 7 --audience --ip2 --ema .98 --batch 2048 --budget 160000 --history 80 --dropout .35 --seed 137
bash scripts/run_context.sh content_v2 --epochs 6 --audience --bge --ema .982 --batch 1536 --budget 135000 --history 80 --dropout .35 --dim 192 --seed 28
```

### Validation and release of the second series

The content and hybrid runs have separate best epochs. After both trainers exit
successfully, `bash scripts/finish_context.sh` snapshots the two checkpoints in
`outputs/rerank/v2_selected`, compares a fixed grid of 14 blends, reloads the
winner and checks the full dev AUC against an independent rank-file evaluation
to within 1e-6. The local publishing step writes `output/v2/prediction.zip` and
`output/v2/prediction.json`. It does not replace `output/prediction.zip`.
Always point any competition upload at the ZIP itself. The adjacent JSON records
local dev scores and digests at export time. The V2 result reported by the user
is **0.7597 official AUC** for a local dev AUC of 0.76221048. See
`output/v2/official_score.json` for the archive SHA256. The complete official metrics are recorded in README.md of this release. Keep later official results separate from the
immutable export reports.

```bash
python scripts/compare_exports.py outputs/rerank/mix3/recheck outputs/rerank/v2_selected/recheck
```

This comparison groups matched dev impressions by slate size and whether the
candidate IDs appeared during training. It uses a paired normal approximation
with user-clustered standard errors. The intervals are descriptive since the
same dev data selected the checkpoints. They do not predict the hidden score.

### Transfer experiment with fine-grained exposure counts

The depth feature counts prior exposure by list length over the previous 4,000
and 30,000 impressions. Whole timestamp groups expire together. Only candidate
IDs, list sizes and timestamps are used for these counts. Training with this
feature requires both `--depth` and `--audience`. The batch builder reads
`depth.npy` only for runs configured to use it.

```bash
python scripts/build_exposure.py --kind depth
bash scripts/run_context.sh temporal_depth --epochs 5 --last-day 11 --audience --depth --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42
python scripts/audit_context.py outputs/rerank/temporal_v2
python scripts/audit_context.py outputs/rerank/temporal_depth
python scripts/compare_transfer.py outputs/rerank/temporal_v2 outputs/rerank/temporal_depth
bash scripts/run_context.sh hybrid_depth --epochs 7 --audience --depth --ip2 --ema .98 --batch 2048 --budget 160000 --history 80 --dropout .35 --seed 137
```

For separate builds of the validation or hidden cache, use
`python scripts/build_exposure.py --kind depth --depth-split test` or
`--depth-split official_test`. This reads the preceding split's last 30,000
rows by event time, including ties at the boundary. A regression test compares
these outputs to the continuous build. This shortcut only applies to depth.
The temporal runs train on days 9–11 and select the checkpoint on day 15.
Days 12–14 provide an additional, distinct comparison. The transfer runs use
no supervised IP2 features. Their scores are not estimates of an official
score for the full six-day IP2 ensemble.

### Audience interest and neighboring impressions

The following commands build the V3 inputs on top of the previous cache.
Each of the three new arrays has 16 FP16 fields per candidate, around 5.7 GiB
for all three splits per feature family. Build once on a machine with sufficient
host RAM and reuse them across runs.

```bash
python scripts/build_exposure.py --kind coexposure
python scripts/build_affinity.py
python scripts/build_exposure.py --kind neighbors
python scripts/pair_interest.py
```

* Coexposure counts displays of article pairs over the preceding 10,000
  impressions. They include conditional probabilities, lift and co-occurrence
  in short lists.
* Affinity uses centered MiniLM and BGE similarities to a reader's supplied
  history, and subcategory matches. It averages prior reader affinities for
  each article over a day, including separate counts by list size.
* Neighbors uses the previous 4,096 impressions. When checking whether a prior
  list contains a candidate, similarity uses only the remaining articles in
  the current list. This avoids increasing similarity for the very item being
  checked. Scores include shorter and longer lists separately.
* For two-candidate impressions, the separate rule combines centered MiniLM,
  centered BGE and subcategory affinity differences with weights 2, 1, 1.
  Each difference is divided by its standard deviation on training days 9–11.
  For each unordered pair use the sum of earlier readers' interest differences
  divided by their count plus 30, and add 0.025 times the current reader's
  difference. An exact tie keeps the ensemble's ranking. The exported rule
  reads public histories, event times, and displayed IDs. The diagnostic
  script also loads training and validation labels to measure ranking quality.

The rolling features use public candidate exposures available strictly before
each timestamp, including earlier impressions in the same split. All rows at
the current timestamp are excluded. No official labels are available locally.
This is a chronological evaluation with access to past displayed lists. A
serving system would have to maintain the same state. The single train/dev
cutoff and repeated model selection limit how well dev gain can predict test
gain. The 12th through 14th have also been used for feature development.

```bash
bash scripts/run_coexposure.sh
bash scripts/run_context.sh temporal_joint --epochs 5 --last-day 11 --audience --coexposure --affinity --ema .98 --dropout .30 --batch 1536 --budget 140000 --seed 42
python scripts/audit_context.py outputs/rerank/temporal_joint
python scripts/compare_transfer.py outputs/rerank/temporal_coex outputs/rerank/temporal_joint
for name in temporal_v2 temporal_coex temporal_joint; do
    python scripts/audit_pair_transfer.py "outputs/rerank/$name"
done
bash scripts/run_context.sh hybrid_coex --epochs 7 --audience --coexposure --ip2 --ema .98 --batch 2048 --budget 160000 --history 80 --dropout .35 --seed 137
bash scripts/run_context.sh content_joint --epochs 6 --audience --coexposure --affinity --bge --ema .982 --batch 1536 --budget 135000 --history 80 --dropout .35 --dim 192 --seed 28
bash scripts/run_neighbor_experiment.sh
bash scripts/extend_content.sh
bash scripts/finish_routed.sh
```

Use new experiment names for repeat runs. The commands above assume fresh
V3 output directories, successful V2 and hybrid_depth runs, and retained
training exit files. The neighbor experiment compares the routed model on
days 12–14 and day 15 before choosing whether to add neighbors to hybrid_joint.
The final script evaluates a fixed grid on all 376,471 dev impressions. Two
diagnostics limit regressions relative to V2 with the pair rule. The AUC on
comparisons between previously unseen articles may decrease by at most 0.0005.
The AUC on lists where most articles are unseen may decrease by at most 0.002.
These are local selection heuristics. Reloaded checkpoints have to reproduce
the four selected metrics from the ranked dev text before test export. The
only file to submit manually for this run is `output/v3/prediction.zip`.

The content extension uses the selected content_joint checkpoint and inserts
16 zero columns for raw neighbor statistics and 16 for their within-list
residuals. It checks predictions on all dev rows before three more epochs at
an initial learning rate of 0.0013. The 103 candidate blends include the
original V2 ensemble with two-item routing as a control. The local release
directory contains the selected checkpoints, grid, and dev comparison.

The selected V3 blend assigns 40% each to hybrid_joint and content_neighbors,
10% to hybrid_depth and 10% to the IP2 score, followed by the two-item rule.
The independent full dev ranking check yielded AUC 0.78038285, MRR 0.42577151,
nDCG@5 0.47116264 and nDCG@10 0.52490566. The earlier V2 blend with only
the pair rule reached 0.77270266. The hidden export covers 2,370,727 impressions
and 93,115,001 candidates. See `output/v3/prediction.json` for the ZIP digest
and the model hashes. Official test metrics require a separate submission.

### V4 chronological experiments

Use the existing V3 feature cache. `containment` uses a trailing window of
8,192 earlier impressions and a recent window of 512, and compares the
fraction of the smaller list covered by the other candidates. Earlier lists
are grouped by width relative to the query. `readership` is a separate
experiment with reader profiles aggregated over six hours. Its projection
comes from the first 100,000 supplied histories in train. Both feature builders
exclude events at the current timestamp. Neither reads the candidate labels.
The two optional arrays each take about 5.7 GiB across all splits.

```bash
python scripts/build_exposure.py --kind containment
python scripts/build_readership.py
bash scripts/temporal_v4.sh temporal_slate --slate-attention
bash scripts/temporal_v4.sh temporal_slate_auc --slate-attention --pair-mix .75
bash scripts/temporal_v4.sh temporal_route --slate-attention --route-aware
bash scripts/temporal_v4.sh temporal_containment --containment
bash scripts/temporal_v4.sh temporal_readership --readership
```

Each model trains only on days 9–11 and validates across days 12–15. The
following numbers include the same pair rule used at V3 inference. The first
column of scores is the impression-weighted mean for days 12–14. These are
development comparisons and are subject to model selection.

| Input or training change | Days 12–14 | Day 15 |
| --- | ---: | ---: |
| V3 temporal baseline | 0.75036 | 0.73801 |
| Slate attention | 0.75319 | 0.73628 |
| Slate attention and pairwise loss | 0.75391 | 0.73747 |
| Slate attention without training on pairs | 0.75363 | 0.73258 |
| Containment | 0.75255 | 0.73921 |
| Reader profile similarity | 0.75133 | 0.73643 |

The slate attention layer compares each item with other valid candidates and
uses within-list normalized features. Pairwise loss averages all positive and
negative comparisons inside each impression before averaging the batch.
`--select-nonpair` trains on all lists and chooses the checkpoint by AUC on
lists longer than two. The two-item rule is unchanged. `--route-aware` also
excludes two-item lists during training and was only used in the ablation.

```bash
bash scripts/run_context.sh hybrid_slate_auc --epochs 6 --audience --coexposure --affinity --neighbors --slate-attention --pair-mix .75 --ip2 --ema .98 --batch 2048 --budget 160000 --history 80 --dropout .35 --seed 137
bash scripts/run_v4_extensions.sh hybrid
bash scripts/run_v4_extensions.sh content
python scripts/check_extension.py outputs/rerank/hybrid_v4/config.json
python scripts/check_extension.py outputs/rerank/content_v4/config.json
bash scripts/finish_v4.sh
```

The V3 checkpoint extension inserts zero-valued columns for the new features.
The optional attention branch starts with zero weights in the corresponding
columns of the output layer. A change in the BF16 matrix shape can affect
rounding. The preflight compares full dev metrics and mean absolute logit
error, and re-evaluates all discrepancies over 0.03, the 512 largest logit
differences and a systematic sample with both networks in FP32. The hybrid
check covered 493 impressions including two outlier predictions and found a
maximum FP32 difference of 0.00000167. The content check covered 489
impressions with a maximum FP32 difference below 0.000001.

The local V4 selector evaluates 94 mixes, including a frozen V3 control.
It uses the same unseen-item regression limits as V3, measured against V3.
The highest overall dev score (0.783346) did not meet the pure unseen-item
limit. The selected model is 20% hybrid_slate_auc, 40% hybrid_v4 and 40%
content_v4, with the two-item rule retained. Re-evaluating the exported
rankings on 376,471 impressions yielded the following scores.

| Full dev | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V3 | 0.780383 | 0.425772 | 0.471163 | 0.524906 |
| V4 | 0.783286 | 0.430186 | 0.476113 | 0.528914 |

The paired AUC difference was +0.002903. A descriptive user-clustered 95%
interval spans +0.002742 to +0.003064. The selected models were tuned on
this development set. The interval does not capture uncertainty in transfer to
the hidden test week. The unseen-only comparison on dev went from 0.776294
to 0.777074. See `outputs/rerank/v4_selected/recheck/matched_dev.json` for
the complete list-level breakdown and `outputs/rerank/v4_selected/grid.json`
for the full grid including the unseen-only diagnostic.

### V5 feature checks and chronological evaluation

The official test week contains far more lists dominated by articles absent
from the training exposures. Restricting to lists with at least two items,
this share was 97.77% on hidden test versus 1.33% on day 15 with the full
training period. There were 5,004 such dev lists, of which 4,225 occurred
from 17:00 onward in the dataset timestamps. This limits the reliability of
a simple full-dev comparison. The time-of-day check is a diagnostic on the
same data used for checkpoint selection.

For the auxiliary experiments, the cutoff is the end of day 11. On day 13
and day 14 the shares were 93.62% and 97.97%. These splits offer a closer
comparison for article turnover, although reader history changes and future
traffic are still different. The cold comparison uses 847,323 matched lists
from 440,141 users across those two days. Each method uses the same fallback
when the two-item rule ties.

Two new feature families are stored on the data disk with local links. Both
require strictly preceding timestamps and use no labels. Overlap counts
displays of a candidate among readers of the same recent historical articles
in a 24,000-impression window, considering distinct articles in the last 50
history entries. Visibility examines relative candidate frequencies just
below, at and above the current list length, over the previous 4,000 and
48,000 impressions. The optional history kernel learns article similarities,
combines them with text similarities and applies an auxiliary preference loss.

```bash
cache_disk=/opt/mind-ip2-storage/cache_v5
python scripts/build_overlap.py --out "$cache_disk"
python scripts/build_exposure.py --kind visibility --out "$cache_disk"
bash scripts/temporal_v4.sh temporal_kernel --containment --history-kernel
bash scripts/temporal_v4.sh temporal_overlap --containment --overlap
bash scripts/temporal_v4.sh temporal_visibility --containment --visibility
python scripts/study_pair_calibration.py
python scripts/audit_cold_days.py outputs/rerank/temporal_{containment,kernel,overlap,visibility,slate_auc,readership,route,v2} --out outputs/rerank/cold_v5_audit.json
bash scripts/temporal_fusion_v5.sh
bash scripts/train_fusion_v5.sh
bash scripts/train_content_v5.sh
bash scripts/train_bge_v5.sh
bash scripts/finish_v5.sh
```

| Early-cutoff model with the pair rule | Days 13–14, majority unseen | Day 15, all |
| --- | ---: | ---: |
| Temporal containment | 0.75063 | 0.73921 |
| History kernel | 0.74793 | 0.73969 |
| Exact history overlap | 0.74912 | 0.73763 |
| Visibility by list length | 0.75055 | 0.74027 |
| Long-history semantic model | 0.75788 | 0.74547 |

The last row combines MiniLM and BGE with 100 history entries, a 192-wide
article encoder, slate attention, and a mixture of list and pair losses.
This changes several settings together. It is a comparison of complete models,
so the improvement cannot be attributed to any one setting. The temporal
model excludes IP2 because that supervised encoder already saw days 12–14.
The paired difference for the two cold-heavy days was +0.007242 with a
descriptive 95% interval of +0.006987 to +0.007497. The comparison was
used to include the two-encoder variant in the full-data grid, alongside a
three-encoder run that adds IP2.

The V5 selector uses 140 candidate blends including V4 as the control.
It adds a requirement that neither the pre-17:00 nor later dev group regresses.
A separate sensitivity check can be run with
`python scripts/audit_transfer_mix.py outputs/rerank/v3_selected/recheck outputs/rerank/v4_selected/recheck`.
It compares paired changes under two stratifications using only observable
input covariates. The fine-grained width, history and novelty weighting is
unstable because of very sparse dev support. On the V3 to V4 comparison the
effective dev sample size was only about 126, and 58% of test rows fell in
strata with fewer than 100 dev rows. Do not use this as an official score
estimate. No code in this workflow submits to the competition.

### V6 completed returns and chronological residual ranking

The reported official AUC values for V4 and V5 were 0.7730 and 0.7740.
The submission hashes and source of the scores are recorded in
`output/v4/official_score.json` and `output/v5/official_score.json`.
The table below uses the labeled development split only.

| Full dev | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V5 | 0.785566 | 0.434959 | 0.481160 | 0.533576 |
| V6 | 0.797240 | 0.446364 | 0.495147 | 0.546515 |

V6 uses the difference between consecutive candidate sets for the same
reader. An article disappearing on the next page can indicate interest or a
change in availability. The structural estimator uses other readers' earlier
pages to estimate that availability. The estimator is fitted on transitions
completed by November 11. An observation is added to the aggregate after
the second page, so neither page can benefit from its own transition. The
implementation batches equal timestamps together and skips ambiguous prior
visits. At inference the aggregate uses prior unlabeled candidate displays,
including earlier pages in the hidden split. This requires chronological
access to the exposure stream. No hidden click labels are available.

To check transfer, two neural models fitted on November 9–11 exclude IP2.
On the 847,323 majority-unseen impressions on days 13–14, adding the revisit
features changed AUC from 0.757876 to 0.765395. The paired difference was
+0.007519. In a separate experiment the day-12 residual tree raised day-14
AUC from 0.754567 to 0.764463 on 396,459 lists with more than two items
and a majority of articles absent through day 12. These comparisons use
different controls and their changes cannot be added together.

The full neural model starts from the V5 fusion checkpoint. The residual
trees use a temporal neural baseline trained through day 11. Per training
impression the objective compares a uniform click to three uniform negative
draws with replacement. Two trees use the exposure and omission features,
one trained on day 12 and one on days 12–14. The third uses days 12–14
with additional estimates of interest. For lists longer than two the
selected score is 60% of raw V5 plus 40% of the extended neural model,
with additive tree corrections of 0.28, 0.21 and 0.21 respectively. For
two candidates the earlier pair margin is updated using completed visits
within 1,800 seconds and prior strength 10. A zero margin retains the
neural ordering.

The grid in `outputs/rerank/v6_selected/grid.json` contains 34 choices.
After selection, the full dev export was rescored from the raw labels on
376,471 impressions with zero invalid rows. All five neural components
matched their saved dev logits exactly. CUDA tree predictions matched
the CPU predictions on every dev candidate scored by the trees. The
paired dev AUC gain over V5 was 0.011674 and the gain over the 5,004
majority-unseen impressions was 0.009345. These are selection-set metrics.
Official scores require an independent evaluation of the submission ZIP.

#### Reproduction from the completed V5 runs

Use fresh run directories and the existing V5 caches, including visibility
features, temporal_fusion_v5 and pair_interest. The S2 environment uses
LightGBM 4.6.0 under the data disk, a C++17 compiler with OpenMP and CUDA
12.9 nvcc for the tree evaluator. Set IP2_NVCC when nvcc is elsewhere.
Run from the project root in the ip2 Python environment. The training and
selection scripts refuse to replace existing runs.

```bash
set -e
r=outputs/rerank
export IP2_STORAGE=/opt/mind-ip2-storage
export PYTHONPATH="$IP2_STORAGE/v6_deps:$PWD"
export IP2_PYTHON="$(command -v python)"
export OPENBLAS_NUM_THREADS=1
mkdir -p "$r/v6"
python scripts/build_exposure.py --kind revisit
python scripts/build_exposure.py --kind omission
python scripts/cache_ranker.py "$r/temporal_fusion_v5" train "$r/v6/early.npy"
bash scripts/temporal_revisit.sh
python scripts/audit_cached_transfer.py "$r/v6/early.npy" "$r/v6/revisit_early.npy" --out "$r/v6/revisit_transfer.json"
bash scripts/train_revisit_v6.sh
python scripts/transition_features.py
python scripts/fit_transitions.py
python scripts/aggregate_transitions.py
python scripts/residual_tree.py --out "$r/v6/omission12" --robust --revisit --omission --until 12 --threads 16 --trees 75
python scripts/residual_tree.py --out "$r/v6/omission14" --robust --revisit --omission --until 14 --threads 12 --trees 130
python scripts/validate_residual.py "$r/v6/omission12" day14
for run in omission12 omission14; do
    python scripts/validate_residual.py "$r/v6/$run" dev
done
bash scripts/evaluate_structural_v6.sh
python scripts/pair_revisit.py
for split in test official_test; do
    python scripts/pair_revisit.py --split "$split" --out "$r/v6/pair_$split.npz"
done
python scripts/select_v6.py
python scripts/check_tree.py
bash scripts/cache_v6_components.sh
bash scripts/finish_v6.sh
```

The final script compares the two full dev exports and validates the raw
candidate order and rank permutation on every official row. The local
archive is written to `output/v6/prediction.zip`. It performs no upload.

### V7 calibration using the earlier reader's neural scores

After a return, the V6 structural estimator provides evidence about each
article on the previous page. V7 compares it with the neural ranking made
for that page. A shared intercept aligns the expected click count across
the page. The article statistics accumulate the differences and normalize
by the sum of prior Bernoulli variances plus a smoothing constant. Other
variants combine the two estimates in odds space or put more weight on
confident returns. Updates are committed only after all impressions at
that timestamp have been scored. The structural classifier and the early
neural model used to build training features use labels through day 11.
For the labeled dev and unlabeled test periods the prior is the frozen
raw V5 ensemble. The dev labels do not enter the return statistics.

A day-12 calibration tree improved day-14 non-pair AUC from 0.763839 to
0.770121 on 410,451 impressions, compared with the day-12 omission tree.
The gain on the majority-unseen subset was 0.006190. The simpler additive
calibration was discarded because it hurt late and majority-unseen dev
impressions. Both calibration trees were evaluated against the same
full V6 prediction. See `outputs/rerank/v7_return_calibration`.

The 30-way dev comparison kept the V6 handling of one- and two-item lists.
The winner uses the V6 neural mix plus 0.70 times the new day-12–14
correction, with zero weight on the old trees. The selected dev AUC was
0.800496, MRR 0.451680, nDCG@5 0.501135 and nDCG@10 0.551761.
Selection and checkpoint validation reuse the same dev split. The result
does not establish the score on the competition's hidden data.

Run the following from a completed V6 workspace with the same environment.
The first two diagnostics are optional and use the temporal model as the
prior throughout. The subsequent training and replay scripts switch to the
frozen full model from day 15. Use fresh output directories for the fits.

```bash
python scripts/audit_return_calibration.py
python scripts/check_calibration_v7.py
python scripts/fit_calibration_v7.py
python scripts/fit_calibration_v7.py --full
python scripts/score_calibration_v7.py
bash scripts/finish_calibration_v7.sh
```

The calibration replay checks both complete dev correction arrays against
the training runs before exporting hidden scores. The final script uses
the selected weights for both splits, evaluates submission-format dev
ranks, and stages a local ZIP in `output/v7`. A separate
`official_score.json` should only be recorded after the competition
returns a score for that exact archive.

### V8 return evidence and a neural correction

The return estimator updates each article's evidence after a completed
return. New inputs summarize differences between posterior and prior
probabilities, the corresponding variance changes and their squared
differences. Separate summaries cover confident transitions, the decay
of earlier observations with a one-hour time constant, and gaps of at most
20 minutes. The neural correction sees normalized per-item values, their
deviation from the current impression and the pooled representation of
the impression. Its training loss mixes all positive–negative comparisons
with a list loss. The tree uses the V7 sampling scheme. No individual
news-ID or reader-ID parameters are added.

For two-item impressions the existing V7 margin is adjusted by the difference
in the reader's previous display counts and by the omission statistic.
The adjustments use the article ordering from the saved pair indices.
Repeated displays get a penalty of 0.5 times log(1 + count) and the
omission log-ratio gets a coefficient of 0.1. Repeated-display penalties
improved accuracy on each day from November 12 to 15. The joint pair
rule changed dev AUC for these 20,126 rows from 0.760012 to 0.763888.
An additional experiment reconstructed reader interests from earlier
estimated click profiles. It did not give a consistent dev improvement
and is omitted from the selected model.

The selected V8 scoring function retains V7's neural blend on lists of
more than two items and adds 0.175 times the V7 tree, 0.20 times the new
network correction and 0.40 times the new tree correction. The analogous
day-12 fits improved day-14 non-pair AUC by 0.000962 over the temporal
V7 control. The full training runs use days 12–14 with frozen out-of-time
logits. Two correction models were reloaded from disk and matched both
saved dev arrays exactly. Full ranking files were scored independently
against the original labels.

| Full dev | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V7 | 0.800496 | 0.451680 | 0.501135 | 0.551761 |
| V8 | 0.801147 | 0.452029 | 0.501657 | 0.552285 |

The gain was 0.006151 on 5,004 majority-unseen impressions and 0.003818
on the 4,132 such impressions with more than two candidates. Excluding the
largest individual two-article pair leaves an overall gain of 0.000681.
Pre- and post-selection diagnostics use the same labeled split, so they
cannot establish official AUC. See `outputs/rerank/v8_selected/recheck`
for the raw-label metrics and group comparisons.

Use the completed V7 setup, original V6/V7 directories and their immutable
caches. Fresh V8 runs can be produced in the project root with the following
commands. All build and export commands are local.

```bash
set -e
mkdir -p outputs/rerank/v8
python scripts/build_v8.py
python scripts/neural_v8.py --run temporal12 --until 12 --epochs 5
python scripts/neural_v8.py --run full14 --until 14 --epochs 5 --dropout .35
python scripts/audit_v8.py day14 --run temporal12
python scripts/audit_v8.py dev --run full14
python scripts/tree_v8.py --until 12
python scripts/tree_v8.py --until 14
python scripts/study_v8_pairs.py
bash scripts/finish_v8.sh
python scripts/check_v8_transfer.py
```

The release script first verifies the full labeled split. Rebuilding
the chronological feature stream with the hidden test rows appended
checks that the training and dev features remain unchanged. After
validation the V8 competition archive is staged in `output/v8`.

### V9 personalization from earlier readers and training clicks

Starting with the frozen V8 scores, V9 makes three changes for lists
with more than two candidates. It preserves the singleton and pair order.

* At each completed return the previous reader contributes a profile to
  each article on the preceding page. The contribution is weighted by
  the change in click probability inferred from the return. Readers at
  the same timestamp are scored before any updates. The selected direct
  correction is 0.30 times column 2 of the response array, clipped to
  ±0.5. This column uses the similarity between the current reader's
  history and the centered article gradient, divided by the square root
  of the sum of squared probability changes plus two. Rebuilding with
  the hidden week appended gave identical features on all dev candidates.
* A four-epoch fine-tune starts at the V6 fusion checkpoint and adds
  the V8 calibration features and 16 reader-response features. It uses
  1,278,076 longer impressions per epoch from days 12–14. In the V8
  ensemble, the fine-tuned model takes the previous model's weight of
  0.40. The same-seed run with the 16 additional inputs zeroed achieved
  standalone non-pair AUC 0.792916 compared with 0.793448 for the new
  model. Replaying its best checkpoint reproduced all saved dev logits.
* A separate seven-coefficient update measures interest in the candidate
  using the reader's labeled training impressions. It compares clicked
  news with displayed alternatives in a projected text space and by
  category and subcategory. A score for the strongest related click is
  included. Exact repeats are excluded from these similarities. The
  update is clipped to ±0.8. Both dev and hidden predictions use labeled
  clicks through day 14. No dev or hidden labels enter these profiles.

For the temporal check, click profiles use days 9–12. The seven coefficients
are fitted with a regularized pairwise logistic objective on day 14 before
17:00. On 49,132 later impressions that day, the two direct corrections
together raised AUC by 0.003629 over the temporal V8 control. That comparison
omits the neural replacement because it was trained through day 14.
The late subset and dev were inspected during development. These changes
are descriptive and do not measure performance on the hidden week.

| Full dev | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V8 | 0.801147 | 0.452029 | 0.501657 | 0.552285 |
| V9 | 0.803920 | 0.455214 | 0.505589 | 0.556114 |

On 5,004 majority-unseen dev impressions, AUC changed from 0.769665
to 0.773277. The paired full-dev difference is +0.002773 with a
descriptive user-clustered 95% interval of +0.002595 to +0.002950.
The raw-rank report covers all 376,471 impressions with zero invalid rows.

For a fresh run, retain the existing V6–V8 caches and use a new V9 output
directory. The default fusion run requires nearly the entire 96 GB GPU.
The commands stage a local submission and make no network requests.

```bash
set -e
mkdir -p outputs/rerank/v9
python scripts/profiles_v9.py
python scripts/reader_response_v9.py
python scripts/reader_response_v9.py --hidden
python scripts/fusion_v9.py --readers
python scripts/fusion_v9.py --run control
python scripts/evaluate_v9.py fusion control
python scripts/past_clicks_v9.py
python scripts/fit_v9.py
python scripts/export_v9.py select
python scripts/export_v9.py test
python scripts/compare_exports.py outputs/rerank/v{8,9}_selected/recheck
python scripts/audit_shift.py outputs/rerank/v{8,9}_selected/recheck
python scripts/audit_v9.py
python scripts/predict_v9.py known
python scripts/predict_v9.py fusion
python scripts/export_v9.py official_test
```

The V9 official test AUC reported by the user was 0.7930. Its hash is
recorded in `output/v9/official_score.json`. The local dev score exceeded
that result by 0.01092. Removing later training clicks also reduced the
measured contribution of those profiles, from +0.001919 for all training
days to +0.000372 through day 11. This comparison changes both the
amount and age of the available history.

