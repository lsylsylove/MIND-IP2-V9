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

### V10 conditional feedback from similar candidate lists

The new features use the same return events and earlier-only priors as
V9. Each list is represented by a normalized sum of 128-dimensional
random sign vectors, one per article, from a fixed seed. For each article
the streaming code accumulates click-probability changes, expected
variance and squared changes in this space. Querying with the current
list gives more weight to earlier displays with similar candidates.
A second set of estimates groups displays by list size and reader history
length. Every event at a timestamp is scored before the state is updated.
Appending the hidden week preserved all 14,045,305 dev feature vectors
on lists of more than two candidates.

A small network learns a score adjustment using the new features and
eight V8 evidence fields. It trains on 361,319 impressions before 17:00
on day 14, with one random click and sixteen random non-clicks per
impression per epoch. The evaluation on the 49,132 later impressions
selected epoch six. Applying this model everywhere at weight 0.25 lowered
full dev AUC by 0.000461. Its gain on the time-separated and majority-unseen
cohorts motivated restricting it to lists where more than half the
candidates were absent from the training exposures. For the day-14
proxy the exposure cutoff is day 12. Dev and hidden predictions use the
complete training exposure index through day 14.

The final score on lists longer than two is the V9 score plus the
following adjustment, clipped to ±0.6.

* Add 0.24 times the centered list-similarity gradient divided by the
  similarity-weighted sum of squared changes plus three.
* For majority-unseen lists also add 0.50 times the network output.
* The gated network and the experiment using the same reader's earlier
  completed returns are omitted. One- and two-item rankings remain unchanged.

The selector compared 21 settings. It retained settings with positive
changes in all four metrics, positive AUC changes on majority-unseen and
wide lists and late impressions, and a positive lower endpoint on the
user-clustered AUC interval for each evaluation. Among results within
0.00002 of the best retained dev AUC, it chose the largest day-14 change.
The earlier proxy omits the V9 neural replacement. Both splits have been
used for selection and the intervals are descriptive.

| Split | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Day 14 late, V9 proxy | 0.766877 | 0.385173 | 0.425153 | 0.481194 |
| Day 14 late, V10 proxy | 0.768806 | 0.387788 | 0.427950 | 0.483774 |
| Full dev, V9 | 0.803920 | 0.455214 | 0.505589 | 0.556114 |
| Full dev, V10 | 0.804237 | 0.455771 | 0.506301 | 0.556757 |

The independent ranking-file evaluation used all 376,471 dev impressions
with zero invalid rows. The change on 4,132 majority-unseen non-pair
impressions was +0.001933 with a descriptive 95% interval from −0.000046
to +0.003911. The full-dev change was +0.000317 with a corresponding
interval of +0.000243 to +0.000391. These do not determine the hidden AUC.

For a fresh run retain the V9 outputs and use empty V10 destinations.
The day caches are under `$IP2_STORAGE/cache_v10`.
The two diagnostics named bench and rolling are optional. The score
record for V9 is checked against the archived ZIP before selection.

```bash
set -e
mkdir -p outputs/rerank/v10
python scripts/build_v10.py
python scripts/bench_v10.py
python scripts/rolling_v10.py
python scripts/train_v10.py
python scripts/gated_v10.py
python scripts/select_v10.py 14
python scripts/select_v10.py 15
python scripts/build_v10.py --hidden
python scripts/predict_v10.py test
python scripts/export_v10.py select
python scripts/export_v10.py test
python scripts/audit_v10.py test
python scripts/predict_v10.py official_test
python scripts/export_v10.py official_test
python scripts/audit_v10.py official_test
```

The two network inputs have different cutoffs for their short-list flags.
The replay code reuses the gated model's feature builder. Both reloaded
networks reproduced every saved non-pair dev prediction exactly. The
final export writes to `output/v10` and makes no network submission.

The conditional network applies to 4,132 of 376,471 dev impressions and
2,172,737 of 2,370,727 hidden impressions. The first-ranked item changed
relative to V9 on 4.74% of dev and 11.74% of hidden impressions. All
172,717 hidden two-candidate rankings stayed fixed. These coverage and
ranking-change figures describe the outputs without estimating hidden
accuracy. See `transfer_v10.json` inside each V10 evaluation directory.

### V11 collaborative reader response

The V11 reader vectors use a sparse binary incidence matrix of 427,100
distinct nonempty histories observed by November 11 and 8,795,207 unique
reader–article edges. Nine subspace iterations on a normalized co-click
matrix give 128 directions. The first direction is discarded. Three
normalized views of the remaining coordinates replace the content profiles
in a separate run of the V9 response estimator. There are no hidden clicks.
The response store is updated after all rows at a timestamp are read.
Appending the hidden period left all 14,045,305 longer-list dev candidate
features unchanged.

Two antisymmetric residual networks use these responses and six list and
history covariates. An item with no response gets a zero residual. Training
uses seeds 8129 and 2163 on 361,319 longer lists before 17:00 on day 14,
with 16 negative draws per click. The earlier V10 proxy remains fixed.
Epochs 7 and 8 were chosen on the 49,132 later lists. The score adjustment
is the mean network output times 0.35, or times 0.80 if the majority of
candidates did not occur in training. Bound the adjustment to ±0.55.
One- and two-item lists retain their V10 order. The two selection periods
have both been inspected. The grid considers 20 choices and prefers late
day 14 among those within 0.000002 of the maximum qualifying dev AUC.

| Cohort | V10 AUC | V11 AUC | Paired change | User-clustered 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Late day 14 proxy | 0.768806 | 0.770021 | +0.001215 | +0.000827 to +0.001603 |
| Full dev | 0.804237 | 0.804427 | +0.000190 | +0.000109 to +0.000272 |
| Majority-unseen dev lists with at least 3 items | — | — | +0.000829 | −0.001146 to +0.002804 |

Full dev scores from the exported ranks were 0.804427 AUC, 0.455946 MRR,
0.506626 nDCG@5 and 0.556956 nDCG@10 with zero invalid rows. The official
archive contains 2,370,727 impressions and 93,115,001 candidates.
The top item changed on 10.21% of hidden impressions. That statistic does
not establish an official AUC. The staged ZIP digest is
9e8af40b77b5af2da2aa3ab977670fe2b92920347366e0a1504b659b56335eea.

A fresh V11 run depends on the frozen V10 and earlier outputs. Use the
project root and the ip2 environment with the V6 dependencies. The cache
directory is cache_v11 alongside cache_v10 on the data disk. Use empty
destinations for new fits, selection and exports. To check an existing
delivery, run only the last two commands.

```bash
set -e
mkdir -p outputs/rerank/v11
python scripts/collaborative_v11.py
python scripts/collaborative_v11.py train test
python scripts/build_v11.py
python scripts/bench_v11.py
python scripts/train_v11.py
python scripts/select_v11.py
python scripts/collaborative_v11.py official_test
python scripts/build_v11.py --hidden
python scripts/export_v11.py select
python scripts/export_v11.py test
python scripts/export_v11.py official_test
python -m unittest discover -s tests -p 'test_v*.py' -v
python -c "from pathlib import Path; from scripts.check_v8_submission import inspect; inspect(Path('output/v11/prediction.zip'))"
```

### V12 reader profiles from earlier choices

V12 starts with V11. It checks the age of the public history before scoring.
On dev, 327,861 impressions matched training readers with unchanged history
lengths. For those rows, the five neural models were replayed with earlier
training clicks appended in chronological order, keeping the last 100 items.
The weighted change was applied only to lists longer than two. All 2,012,633
matched hidden impressions already had longer histories, so the hidden run
appended no clicks. This length check was audited for these specific data
files. It is insufficient to establish freshness on arbitrary new snapshots.

For each earlier training impression with P clicks and N unclicked articles,
each clicked item contributes +1 and each unclicked item contributes −P/N.
These centered choices form a text profile and a subcategory profile. A
third profile uses the collaborative representation of clicked articles.
The three profiles provide 18 response features from visits completed
strictly before the query. The previous visit must also follow the label
cutoff. Profiles for the temporal check use labels through day 12. Profiles
for dev and hidden inference use labels through day 14.

A regularized pairwise logistic regression fitted a temperature and 18
coefficients on 361,319 longer lists before 17:00 on day 14, with one
sampled click and 12 negatives per list. The selection compared 30
combinations. It required gains in all four metrics over V11, positive
lower bounds for the paired AUC change over V11, and positive incremental
AUC overall and on lists longer than 40 after refreshing histories in
both evaluation periods. It maximized the smaller incremental AUC gain.
The selected model scales V9 personal feedback by 0.85 and adds the new
profile correction at weight 0.25, or 0.75 when over half the candidates
were unseen in the reference exposures. This correction is clipped to
±0.5. The original two-candidate rule remains unchanged.

| Selection data | V11 AUC | V11 with updated histories | V12 AUC | Gain after history update | User-clustered 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late day 14, longer lists | 0.770021 | 0.771259 | 0.771436 | +0.000176 | −0.000009 to +0.000361 |
| Full dev | 0.804427 | 0.805810 | 0.806048 | +0.000238 | +0.000189 to +0.000287 |

The dev results from exported ranks include 376,471 valid impressions and
zero invalid rows. MRR was 0.457424, nDCG@5 was 0.508542 and nDCG@10 was
0.558753. The intervals describe the inspected data and omit selection
uncertainty. The day-14 incremental interval includes zero. Halving personal
feedback without the profile correction raised dev AUC to 0.806324 but
lowered day-14 AUC by 0.000340 relative to its refreshed control.

Majority-unseen lists comprise 1.33% of dev and 97.77% of the hidden set.
Only 4,132 dev lists were majority-unseen with more than two items. On
those rows the incremental gain was 0.000218 with a user-clustered 95%
interval of −0.000955 to +0.001391. The hidden archive changed the top
article on 4.04% of impressions compared with V11. Its 2,370,727 rows
cover 93,115,001 candidates. The local checks establish file consistency.
Only a competition result can establish the official AUC.

The staged file is `output/v12/prediction.zip`. Its SHA256 is
`2439087b980ed24c43c22a492788f2dade0005100013203f905749980b019af8`.
The commands below require the completed V11 workspace and earlier caches.
Use fresh V12 directories for training and export. To verify an existing
release, use the last two commands only.

```bash
set -e
mkdir -p outputs/rerank/v12
python scripts/replay_history_v12.py
python scripts/temporal_v12.py
for d in 12 14; do
    python scripts/feedback_v12.py fit "$d"
    python scripts/feedback_v12.py features "$d"
done
python scripts/fit_v12.py
python scripts/select_v12.py
python scripts/feedback_v12.py features 14 --hidden
python scripts/export_v12.py select
python scripts/export_v12.py test
python scripts/export_v12.py official_test
python scripts/audit_v12.py
python -m unittest discover -s tests -v
```

### Two-candidate sensitivity check after V12

Run `python scripts/study_pairs_v13.py` to recreate the experimental
tables under `outputs/rerank/v13`. The script fits a logistic regression
with one intercept per article pair on earlier labeled rows. At prediction
time it discards the intercepts and compares the reader's affinity score
with the smoothed mean for strictly earlier readers of the same pair.
The original pair rule and its feature scaling remain fixed.

At a correction weight of 0.10, the day-11 fit improved two-candidate
AUC on days 12 through 15 by 0.001044, 0.003188, 0.000570 and 0.002584.
On dev that equates to 52 net correct orderings among 376,471 total
impressions. The dev interval clustered by article pair spans −0.000097
to +0.005265 for the pair subset. Using labels only through day 10 gave
a small regression on day 14. With this sensitivity and limited coverage,
the experiment remains separate from the V12 archive.

### V12 official feedback and comparison with V9

The user reported **0.7930 official AUC for V12**, equal at the reported
precision to V9. The local V12 digest is recorded alongside the report in
`output/v12/official_score.json`. The competition receipt and the actual
uploaded bytes were unavailable for independent verification.

`python scripts/inspect_v12_archives.py` checks the raw hidden impressions,
the two local ZIPs, their digests, candidate counts and both permutations.
The ZIPs differ on 1,980,666 of 2,370,727 rows. The first article changed
on 396,254 rows. No changes occurred in the 172,717 two-article rows.
See `outputs/rerank/v12/v9_v12_archives.json`.

`python scripts/diagnose_v12.py` replays the score changes and isolates
the effect of updating the dev histories. The replay matches all V12 dev
scores exactly. All model versions use the same five neural history
branches and mixture weights. Applying their shared history update to
each version gives the following comparison on labeled dev.

| Dev configuration | Original histories | Refreshed histories |
| --- | ---: | ---: |
| V9 | 0.803920 | 0.805323 |
| V10 | 0.804237 | 0.805670 |
| V11 | 0.804427 | 0.805810 |
| V12 | 0.804476 | 0.806048 |

The V9 history change was +0.001403, or 65.9% of the observed +0.002129
from the original V9 to the released V12. With identical refreshed histories
the increment was +0.000726. With both using the original histories the
increment was +0.000556. These are two orders of applying interacting
changes. Neither is an estimate of the official score. The public hidden
histories required no supplementation.

Among lists with more than 40 articles and a majority absent from training
exposures, dev has 20 rows (0.0053%) and the hidden test has 799,688
(33.73%). This subgroup is too small on dev for reliable selection. Even
across all 4,132 majority-unseen dev rows longer than two, the equal-history
AUC change of +0.002368 has a user-clustered interval of −0.000069 to
+0.004805. Diagnostics are in `outputs/rerank/v12/v9_v12_diagnosis.json`.

### Reassessment of temporal selection after V12

A label cutoff and an article novelty cutoff serve different purposes.
V10–V12 used a day-12 article index in their late day-14 proxy. Their
corrections saw labeled impressions on day 14 before 17:00. An article
absent through day 12 could therefore already be familiar to the fitted
correction. This affects the interpretation of the slice. No hidden clicks
were used in fitting.

The raw TSV audit finds that **zero** of the 49,132 late day-14 longer
lists have a majority of articles absent from the morning training lists.
The earlier index marked 49,086 such lists as majority-unseen. The actual
minimum proportion of articles previously displayed that morning was
two thirds. In contrast, 2,187,681 of 2,198,009 longer hidden lists have a
majority absent from the day-14 morning training lists. This comparison
uses just those morning impressions. The separate 97.77% statistic for
the full hidden set uses all training exposures and includes two-item lists.

The original time check can still assess performance later on the same
day. Its positive gain cannot be used as evidence of article cold-start
transfer. Under the original protocol the V12 proxy gained 0.003064 over
the V9 proxy at the same refreshed history coverage. Both proxies use an
earlier neural baseline, so neither reproduces the submitted model in full.

The replacement control initializes a neural ranker from a checkpoint
trained through day 11, fits on 445,817 lists from day 12 and evaluates
410,451 lists on day 14. The intervening day supplies only chronologically
available display evidence. Training histories use past clicks through day
11 and day-14 histories through day 12. Across 396,459 majority-unseen
day-14 lists, 143,735 have more than 40 candidates. Each complete prior
list and return must precede a query to enter the streaming statistics.
The day-14 reference is the temporal V8 system with refreshed histories.
The full dev reference is V12. Their absolute AUCs are not directly
comparable. The day-14 and dev results remain development diagnostics
because both periods have been inspected during model design.

Run the following in an existing V12 workspace. The raw cutoff audit
requires the novelty output, which uses the V13 diagnostic arrays described
below. The model fit needs a new seed directory. Transfer evaluation can
be rerun against existing saved epochs.

```bash
mkdir -p outputs/rerank/v13/holdout
python scripts/holdout_data_v13.py
python scripts/holdout_v13.py 7941
python scripts/transfer_v13.py 7941
```

### V13 experimental branches

The matched-return estimator compares each completed return to at most
96 prior visits involving the same article in the preceding three hours.
It excludes the current reader and ties. It removes the target article
from both list overlaps. Two GPU runs fit three click estimators each
using day 12–13 data. Their inputs progressively add the second visit and
the matched-return observations. A lower click prediction loss on day 14
alone is insufficient to select a ranking model. On dev the ensemble of
two residual networks estimated from these observations actually lost
0.002735 AUC at weight one, despite gaining 0.002963 on the same-day
evening check. Using the same early neural prior for dev as for training
only reduced that loss to 0.002318.

The seven-epoch V9 fine-tune and the seven-epoch earlier checkpoint control
are stored separately. The V9 fine-tune uses all day-14 longer lists.
Its best standalone non-pair dev AUC was 0.797890. The best full-dev
ensemble change over 21 trials was +0.000046 and the corresponding
majority-unseen dev subset declined. The earlier checkpoint control trains
on the morning of day 14 and is subject to the overlap diagnosis above.
Neither branch changes any released prediction archive.

To recreate the exploratory branches, run from the project root with
fresh destinations. Training and inference use the ip2 environment and
the local V6 dependencies. The hidden feature replay checks dev prefix
equality. No command in this block submits to the competition.

```bash
set -e
mkdir -p outputs/rerank/v13
python scripts/retention_v13.py
python scripts/posterior_v13.py
python scripts/innovation_v13.py
python scripts/bench_v13.py
python scripts/fusion_v13.py fusion 3842
python scripts/fusion_check_v13.py fusion
python scripts/timecheck_v13.py
python scripts/residual_v13.py
python scripts/align_v13.py
python scripts/fresh_v13.py
python scripts/novelty_v13.py
python scripts/audit_cutoffs_v13.py
python scripts/retention_v13.py --hidden
python scripts/posterior_v13.py --hidden
python scripts/innovation_v13.py --hidden
```

After completing the day-12 control and raw audit, run
`python scripts/verify_transfer_cutoff.py` to check the independent counts.
The transfer evaluator rejects a novelty cutoff earlier than the last
fitted timestamp and queries at or before the reference cutoff.

In run 7941, the fifth epoch at weight 0.40 gained 0.005217 AUC on the
143,735 day-14 majority-unseen long lists against the earlier control.
The identical change lost 0.002239 on full dev against the stronger V12
baseline. The best full-dev addition reached 0.806124 at epoch three
and weight 0.05. This setting lost 0.000285 on the 4,132 dev lists with
a majority absent from all training exposures and more than two candidates.

A second check, `python scripts/substitute_v13.py`, tested reducing older
return corrections while adding the new branch. The best full-dev value
was 0.806167 with the third epoch at weight 0.10 and a reduced V8 tree
contribution. The gain was 0.000118 overall, but the majority-unseen
dev subset lost 0.000903. None of the 25 additive and 36 replacement
combinations passed the respective cross-period checks. The day-14
reference lacks several components of the deployed V12 ensemble, so its
larger gain must not be treated as a hidden-test gain. No V13 submission
was promoted in this experiment.

### V14 session residual, preliminary

The new branch reconstructs the reader's previous slate within 24 hours.
It uses a day-11 neural prior and completed-return probabilities. A tie
at either endpoint invalidates the transition. Features compare repeated
articles, text similarity to the prior slate, and the change in expected
category affinity after a return. No future visit contributes to a
current query. The model fits 240,465 day-12 impressions with more than
two candidates and an eligible prior visit. Two seeds (1427 and 9137)
each trained for six epochs with 12 sampled negatives per positive.

Run from the project root with the ip2 environment and local V6 dependencies.
The early neural scores for official_test are a prerequisite for hidden replay.
Use a fresh output directory for training and preserve any previous checkpoints.

```bash
python -m unittest discover -s tests -p test_session_v14.py
python scripts/session_v14.py
python scripts/rank_session_v14.py
python scripts/audit_session_v14.py
python scripts/session_v14.py --hidden
python scripts/replay_session_v14.py
```

At weight 0.25, day-14 non-pair AUC improved by 0.000308 over the
temporal V8 control. Full dev improved by 0.000069 over V12, to
0.806117. Without the dev-only history refresh, dev improved by 0.000121.
The gain on 4,132 majority-new dev non-pair rows was 0.000461 with a
descriptive user-clustered 95% interval of [-0.000240, 0.001163].
This weight was selected using dev. The two periods have different
baselines and none of these comparisons measures hidden-test AUC.

### V15 conditional article response

This experiment estimates how the response to an article varies with the
reader's predicted interest, history similarity, exposure count and list
length. It compares a day-11 neural prior with the corresponding posterior
estimated from a completed return. The online estimator stores weighted
first and second moments and estimates the slope of the residual for each
article. All rows at a timestamp are scored before any return at that
timestamp updates the estimates. Responses from lists with at most two
candidates are excluded. The production run checks that appending the
hidden week leaves every development feature unchanged.

Training uses 445,817 day-12 lists with at least three candidates. The
first fit combines a regularized linear calibration and two networks
(seeds 1521 and 5181). A second fit uses three seeds (1537, 2015, 9371)
and accounts for 95 existing feedback features plus log list length.
Only the second fit's conditional network contributes at inference. Both
fits use pairwise softplus loss. Feature ablations isolated sensitivity
to reader interest from article popularity. The unrestricted first
network at weight 0.4 gained 0.000620 AUC on day 14 but lost 0.000366
on full dev. We excluded that standalone variant.

The selected version scales the first correction by estimated prior
information divided by that information plus five. On lists with a strict
majority of articles absent from training exposures, it uses half that
correction plus 0.2 times the mean controlled prediction. Other lists
use the first correction alone. Lists of one or two items retain V14
scores exactly. The novelty cutoff is day 12 in the day-14 proxy and
day 14 for full dev and hidden replay. Use scripts/select_response_v15.py
and scripts/route_response_v15.py for the exact width and novelty rules.

| Evaluation | V14 AUC | V15 AUC | Difference |
| --- | ---: | ---: | ---: |
| Full dev | 0.806117 | 0.806550 | +0.000433 |
| Dev with original histories | 0.804597 | 0.804917 | +0.000320 |
| Day 14, longer than two | 0.771390 | 0.771638 | +0.000247 |
| Late day 14 with stronger reference | 0.771565 | 0.771647 | +0.000082 |

The day-14 majority-new group with more than 40 candidates gained
0.000104 AUC over its temporal reference across 143,735 lists. On the
4,132 majority-new dev lists with more than two candidates the gain was
0.000054, with a descriptive user-clustered interval of
[-0.000780, 0.000889]. Selection used both periods, so these intervals
do not account for model selection. Of 2,198,009 hidden lists longer
than two, 2,172,737 take the majority-new branch. The full dev gain
therefore provides limited evidence about the likely hidden gain.

The commands below assume an existing V14 workspace, its upstream caches,
the ip2 Python environment and V6 dependencies on PYTHONPATH. Use a fresh
V15 directory for refitting. The selected files include digests of the
training inputs and source. The replay checks the stored dev correction
element by element, then the export evaluates the generated dev ranks
independently and checks the original impression and candidate order.

```bash
python -m unittest discover -s tests -p test_response_v15.py
python scripts/response_v15.py
python scripts/rank_response_v15.py
python scripts/audit_response_v15.py
python scripts/select_response_v15.py
python scripts/support_response_v15.py
python scripts/controlled_response_v15.py
python scripts/choose_controlled_v15.py
python scripts/route_response_v15.py
python scripts/response_v15.py --hidden
python scripts/replay_response_v15.py
python scripts/export_response_v15.py
python scripts/audit_archive_v15.py
```

### V16 conditional response to co-displayed articles

For each ordered pair of articles A and B, the new estimator accumulates
the response to A in earlier visits that displayed both A and B. Each
previous visit must start after day 11, have at least three candidates
and have completed its return strictly before the query. The rolling
window covers at most 32,768 earlier impression records. Timestamp ties
move together. The pair table is rebuilt in blocks with local integer
indices to bound memory. Including the hidden week preserved the entire
day-15 feature array.

The estimator subtracts the article's average response scaled by the
pair's information content. Four pools aggregate these conditional
responses across other articles in the current list. They use uniform
weights, higher weights for informative rare combinations, competitors
with above-average prior logits, and frequent co-displays, respectively.
Training fits a pairwise logistic correction with 96 nuisance features
from V8 and V15. Two nonlinear alternatives and two ways of subtracting
historical means were also compared. The selected model uses only the
linear coefficients of the first five components per pool, with the
baseline temperature divided out and weight 0.4. The test replay runs this
linear calculation directly and checks exact equality to the corresponding
development predictions from the full experimental implementation.

This adjustment improved day-14 long lists but degraded long lists on
dev when applied everywhere. The selected policy adjusts lists with 3–40
candidates, and longer lists when a strict majority were absent from
training exposures. All other lists retain V15 ranks. Only 20 majority-new
dev lists are longer than 40, so the aggregate long-list change there is
effectively zero. The reported diagnostics were used during selection.

| Period | V15 AUC | V16 AUC | Difference |
| --- | ---: | ---: | ---: |
| Full dev | 0.806550 | 0.806703 | +0.000153 |
| Original dev histories | 0.804917 | 0.805028 | +0.000111 |
| Day 14, longer than two | 0.771638 | 0.772175 | +0.000538 |
| Late day 14 with stronger reference | 0.771647 | 0.772224 | +0.000578 |

Among the 396,459 majority-new day-14 lists, the AUC gain over V15 was
0.000554. The gain was 0.000813 for lengths 11–40 and 0.000122 for lengths
over 80. Reweighting those day-14 observations by public test list size,
history length and six-hour time bins gave a change of 0.000535 over V15
and 0.000778 over V14. Each included bin had at least 100 labeled rows.
This comparison covers 2,172,300 of 2,172,737 majority-new test lists
longer than two. It only describes a reweighted day-14 experiment and
cannot measure or predict the official hidden score.

Run these commands from an existing V15 workspace. The training process
used about 8.93 GiB of peak allocated device memory. The paired feature
builder used 12 OpenMP threads. Retain the V15 scores, audit artifacts
and model files because the replay validates the parent selection.

```bash
python -m unittest discover -s tests -p 'test_*v16.py'
OMP_NUM_THREADS=12 python scripts/paired_response_v16.py
python scripts/rank_pairs_v16.py
python scripts/center_response_v16.py
python scripts/transfer_pairs_v16.py
OMP_NUM_THREADS=12 python scripts/paired_response_v16.py --hidden
python scripts/replay_pairs_v16.py
python scripts/export_pairs_v16.py
python scripts/audit_archive_v15.py v15 v16
```

The final V16 archive contains 2,370,727 rankings for 93,115,001
candidates. The independent ZIP readback checked every row ID, length and
rank permutation against the public raw impressions. The first choice
changed on 60,571 lists relative to V15. One- and two-item lists were
identical. The archive SHA-256 is
`4503ca60d8c408d69a909b80d22f37fcb517645fbb604441f4b5a8a95b178943`.
The archive is local. An official score requires the organizer's evaluation.

### V17 exploratory sensitivity check

`python scripts/probe_v17.py` computes a smoothed within-impression AUC
gradient across every clicked/non-clicked pair on the labeled periods.
This is a diagnostic that uses labels. Its derivatives and feature
statistics are unsuitable as prediction features. The gradient was
checked against a finite difference on a synthetic batch. A shared
gradient direction can disagree with the effect on actual discrete
rankings.

`python scripts/context_v17.py` tests four corresponding adjustments
at three strengths. These cover time since previous exposure and late
omission rates, audience and width, visibility around the current
list length, and their average. Normalization uses a day-12 sample
with seed 1712. The first adjustment at 0.05 gained 0.000181 dev AUC
but lost 0.000205 against the stronger late reference. All twelve
variants lost AUC in that comparison. No V17 archive was promoted.
The complete metrics are in `outputs/rerank/v17/context.json`.

### V18 matched previous pages

The V18 experiment estimates article response among up to 1,024
immediately preceding completed returns. It excludes the current reader,
tied timestamps, pages with fewer than three candidates and visits that
started before day 12. If an eviction would split a timestamp group, it
drops that whole group. The matching score removes the target article
from both pages. Four kernels compare the remaining candidates by squared
cosine, its cube, containment and containment on shorter pages. The
response is an estimated change in probability relative to a frozen
day-11 predictor. The C++ code only reads displays, reader identifiers,
time, frozen scores and previous return probabilities.

The day-12 pairwise fit includes 128 existing nuisance features, separate
linear coefficients for lists longer than 40 and neural corrections with
seeds 1819 and 7981. The streaming estimator passed the prefix check on
all 14,045,305 development candidates in lists longer than two. Twelve
initial variants and 15 variants with centering or a long-list fallback
failed the cross-period selection. In a separate test confined to lists
of 3–10 articles, all six adjustments lost AUC on the majority-new
subset with original dev histories. That subset is small and noisy.
For example the uncentered network at 0.4 gained 0.000137 on full dev
and 0.000165 on day 14, while the original-history majority-new subset
changed by -0.000699 with a descriptive interval of [-0.001812, 0.000413].
No V18 archive was promoted.

```bash
python -m unittest discover -s tests -p test_slate_kernel_v18.py
OMP_NUM_THREADS=16 python scripts/slate_kernel_v18.py
python scripts/rank_kernel_v18.py
python scripts/select_kernel_v18.py
python scripts/center_kernel_v18.py
python scripts/short_kernel_v18.py
OMP_NUM_THREADS=14 python scripts/slate_kernel_v18.py --hidden
```

### V19 page-length transitions

For each previous reader, the first and second page must be at most
one hour apart and contain at least three items each. The two pages
must have at least two shared items. Each completed transition updates
both forward retention and backward retention relative to the fraction
of other articles in common. Four bins distinguish the relative length
of the opposite page. Evidence decays with a three-hour time constant.
The same-timestamp queries all precede updates. These features use no
click labels. All development feature values matched when recomputed
with the public test week present.

The day-12 linear and neural fits used the same 128 nuisance features as
V18. The two network seeds were 1913 and 5127. None of the 16 candidate
updates passed both temporal and development checks. For example the
neural asymmetry estimate at weight 0.2 gained 0.000120 AUC on dev and
lost 0.000168 on day 14. A second, exploratory probe isolated four
consistent long-list derivatives. The mixed adjustment at 0.025
increased full dev AUC by 0.000017 but lost 0.000040 MRR, 0.000043
nDCG@5 and 0.000040 nDCG@10. None of the nine long-list alternatives
was selected. The cache is stored on the data disk in
`$IP2_STORAGE/cache_v19`.

```bash
python -m unittest discover -s tests -p test_resize_v19.py
python scripts/resize_v19.py
python scripts/rank_resize_v19.py
python scripts/select_resize_v19.py
python scripts/diagnose_resize_v19.py
python scripts/wide_resize_v19.py
python scripts/resize_v19.py --hidden
```

### V20 return-time residuals

The return-time model counts a prior page only after the entire observation
window (90, 300, 1200 or 3600 seconds) has elapsed. A reader who has not
returned by that horizon contributes a zero. For each horizon, risk groups
use list length, history length, time since the previous visit and time of
day. The current page and same-second outcomes are excluded. The residual
between the observed and expected return is weighted by the earlier ranker's
article preferences. Four tests cover the temporal and input contracts.

The day-12 linear fit and two GPU runs (seeds 2019 and 8257) used the
V18 control features. None of 12 updates passed selection. A conditional
neural update at weight 0.5 gained 0.000403 AUC in the evening control
but lost 0.000454 on the full day-14 control and 0.000602 on dev.
Appending the unlabeled week left the day-15 feature array unchanged.

```bash
mkdir -p outputs/rerank/v20
python -m unittest discover -s tests -p test_hazard_v20.py
python scripts/hazard_v20.py
python scripts/rank_hazard_v20.py
python scripts/select_hazard_v20.py
python scripts/hazard_v20.py --hidden
```

### V21 residuals against a frozen V16 reference

V18–V20 trained with an early neural score and a set of control variables.
V21 instead fits the remaining errors of a temporal V16 ensemble. The
day-13 reference uses the day-12 versions of the trees and neural
corrections. V7 requires its original single-precision calibration features.
Rounding them to the V8 cache precision before tree inference changed 70
of the 50,000 predictions in a parity check. With the original precision,
both trees reproduced the corresponding day-14 samples exactly. The
reconstructed V16 reference matched every stored day-14 score.

The fit contains 356,529 non-pair impressions and 15,022,777 candidates
from November 13 before 16:00. This cutoff preserves a substantial set of
new articles on November 14. Only 4,391 evaluation lists have a majority
of articles unseen at the end of November 13. With the earlier cutoff
there are 385,270 such lists, including 134,908 longer than 40. Evaluation
uses this revised novelty index while the frozen V16 score retains its
original routing. Earlier checkpoints were selected with day-14 or dev
feedback. All figures here are development diagnostics.

The 96 inputs concatenate V18, V19 and V20. A regularized pairwise
logistic model fits a global temperature and coefficients, then partially
pools three list-length groups (3–10, 11–40 and 41+). Two MLPs trained
for five epochs each with seeds 2129 and 8153, 16 negatives per list,
BF16 forward computation and AdamW. Peak PyTorch allocation was 5.21 GiB.
For conditional inference, the score with the response columns zeroed is
subtracted to remove the contribution of supporting counts and other
context alone. The first 18 uniform updates failed the combined checks.
Six follow-up variants used the V16 routing rule and a choice of wide-list
fallback. The selected variant (index 3) applies 0.25 times the conditional
neural correction on 3–40 items or majority-new longer lists and 0.25
times the conditional width-specific linear estimate on the remaining
long lists. It leaves the one- and two-item rankings unchanged.

| Labeled evaluation | V16 AUC | V21 AUC | Paired change |
| --- | ---: | ---: | ---: |
| Day 14, more than two items | 0.772175 | 0.772751 | +0.000576 |
| Day 14, evening control | 0.772224 | 0.772606 | +0.000382 |
| Full dev with original histories | 0.805028 | 0.805180 | +0.000152 |
| Full dev with refreshed histories | 0.806703 | 0.806847 | +0.000144 |

The descriptive user-clustered 95% interval on the full dev AUC change
is [+0.000066, +0.000223]. Model selection used these same comparisons.
The day-14 majority-new gain was +0.000597 and the corresponding gain on
81+ items was +0.000066 with an interval spanning zero. Standardization
by list width, history length and time of day gave a day-14 gain of
+0.000585 across cells covering 99.95% of majority-new hidden non-pair
impressions. This calculation uses only public cohort counts from the
hidden week. It cannot estimate absolute official AUC.

Use the completed V16 setup and the three feature builders above, including
their hidden-week runs. The day-13 cache uses the data disk. Set the
local LightGBM path and activate the ip2 environment as in V6.

```bash
set -e
mkdir -p outputs/rerank/v21 $IP2_STORAGE/cache_v21
python -m unittest discover -s tests -p test_offset_v21.py
python scripts/day13_v21.py
python scripts/features_v21.py 14 15 16 18 19 20
python scripts/control_v21.py
python scripts/train_offset_v21.py
python scripts/route_offset_v21.py
python scripts/transfer_offset_v21.py
python scripts/replay_offset_v21.py
python scripts/export_offset_v21.py
python scripts/audit_archive_v15.py v16 v21
```

### V22–V24 re-examination of the personalized corrections

The following investigation holds the V9 history refresh fixed. It first
reconstructs the stored dev scores exactly and then switches all non-pair
lists through the familiar or majority-new branches. The latter two rows
vary routing only. Both keep the same dev content and labels, so neither
row estimates performance on new articles.

| Routing on dev | V9 | V10 | V11 | V12 | V21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original routing | 0.805323 | 0.805670 | 0.805810 | 0.806048 | 0.806847 |
| Familiar branch | 0.805323 | 0.805659 | 0.805805 | 0.806036 | 0.806836 |
| Majority-new branch | 0.805323 | 0.804020 | 0.803818 | 0.803903 | 0.804191 |

The V10 step lost 0.001302 in the last row. The competition split uses
the majority-new route for 2,172,737 of 2,198,009 lists longer than two.
Only 4,132 such lists take that route in dev, with just 20 longer than
40. This motivated checking the previous weights separately on a matching
same-day control and a different-article control. The two earlier official
reports of 0.7930 for V9 and V12 are insufficient to attribute the
difference between local and official progress to any one component.

V22 learns the list and reader adjustments jointly on the 356,529 early
day-13 lists used by V21. The new reader head is antisymmetric in the
personalized inputs. The fit combines early supervised choices through
day 12 with collaborative responses and article-list context. Both seeds
(2281 and 3739) trained for five epochs each. The two-item path is frozen.
The 18 uniform variants failed the full checks. The follow-up restricted
replacement to lists longer than 40, yielding dev AUC 0.806925. The
independent audit of the evening control found a regression of 0.000467
when the old day-14 morning fits were actually included in the reference.
The V22 package is retained as an experiment.

V23 trains a small set network directly from the ranking loss of a later
reader. Each item sees up to 48 earlier completed returns from the last
six hours. The implementation removes the current reader, excludes the
query timestamp and drops partially included timestamp groups at the
window boundary. The two fits (2399 and 9311) used six negative samples
per positive and five epochs each. None of 12 variants passed selection.

V24 starts from V21. For lists of 41 or more candidates, the full V10
correction is retained, the V11 and V12 reader corrections are scaled by
0.6 and the new joint reader head contributes at 0.2. All other scores
match V21. Among 16 configurations only index 10 passed the combined
selection. The following intervals cluster by user and do not account for
configuration selection.

| Comparison | AUC change | Descriptive 95% interval |
| --- | ---: | ---: |
| Full dev vs V21 | +0.000060 | [+0.000046, +0.000073] |
| Original histories vs V21 | +0.000111 | [+0.000096, +0.000125] |
| Day 14 vs earlier-only reference | +0.000272 | [+0.000253, +0.000291] |
| Evening vs matched V21 | +0.000022 | [−0.000025, +0.000069] |

The earlier-only reference excludes the day-14 morning fits and includes
the temporal V8 baseline, the V9 reader terms, V10 direct list term and
V14–V21 adjustments. The evening comparison includes the earlier morning
fits. Its interval includes zero. Full dev measured 0.806906 AUC,
0.459232 MRR, 0.510378 nDCG@5 and 0.560441 nDCG@10 when scored again
from the rank file.

```bash
set -e
mkdir -p outputs/rerank/{v22,v23,v24}
python scripts/review_v22.py
python scripts/evidence_v22.py
python scripts/unify_v22.py
python scripts/select_joint_v22.py
python scripts/blend_joint_v22.py
python scripts/audit_joint_v22.py
python scripts/replay_joint_v22.py
python scripts/export_joint_v22.py
python scripts/audit_archive_v15.py v21 v22
python scripts/events_v23.py
python scripts/set_rank_v23.py
python scripts/check_set_v23.py
python -m unittest discover -s tests -p test_research_v23.py
python scripts/compare_v24.py
python scripts/replay_v24.py
python scripts/export_v24.py
python scripts/audit_archive_v15.py v21 v24
```

### V25 and V26 history alignment

The V25 experiment measures title and abstract overlap, named-entity
matches, three text embedding similarities and two category matches.
The IDF document set includes 83,835 distinct articles from earlier
histories and training exposures through day 11. Text and entity fields
of new articles are transformed using the same hashing and IDF rule.
The six statistics for each relation include the two strongest matches,
two normalized sums and two recency summaries. The broad history covers
up to 80 prior clicks. A separate window contains up to 24 known clicks
from training. Padding and exact article repeats are excluded. Neither
dev nor hidden clicks are added to the user profiles. The earlier
cutoff is day 12 on both temporal splits and day 14 on dev and test.

V25 uses two network seeds (2521 and 1979) and a linear model. None of
18 alternatives passed all the V24 controls. The neural recent-click
increment at weight 0.2 raised dev AUC by 0.000065 and the corresponding
original-history AUC by 0.000245. The small majority-new dev group
declined by 0.000071. V26 addresses the mismatch in the day-13 reference
by incorporating its own history refresh before fitting. The earlier
checkpoint reproduced the original scores with a mean absolute error of
0.00000036. Histories were extended for 269,908 of the 356,529 fitting
impressions. V26 uses separate branches for broad and explicitly labeled
click history, with the latter disabled when the match vector is empty.
Three seeds (2609, 6173 and 9547) trained for six epochs each. The extra
day-14 check uses the refreshed earlier checkpoint from the V13 holdout.

```bash
set -e
mkdir -p outputs/rerank/{v25,v26}
python scripts/stress_v24.py
python scripts/lexical_v25.py
python scripts/interest_v25.py 13 14 15
python scripts/train_interest_v25.py
python scripts/check_interest_v25.py
python scripts/interest_v25.py 16 17 18 19 20 21 22
python scripts/refit_v26.py
python scripts/matched_interest_v26.py
python scripts/check_v26.py
python -m unittest discover -s tests -p 'test_*v2*.py'
```

V26 passed the full checks for indices 0, 6 and 8. Index 8 maximized
the weakest of the four full-cohort lower limits. Its correction is 0.75
times the local head, averaged over three seeds, normalized by the fitted
temperature and clipped before scaling. It is applied only to lists of
at least three. The local head uses broad interest matches as context
for the previous training clicks. All 44,994 non-pair dev impressions
without a previous training impression retain their earlier ranking.

| Labeled comparison | V26 minus V24 AUC |
| --- | ---: |
| Day 14 | +0.000322 |
| Day 14 with refreshed earlier history | +0.000309 |
| Day 14 evening, including earlier morning fits | +0.000404 |
| Dev with original histories | +0.000407 |
| Dev with refreshed histories | +0.000203 |

Full dev rank-file evaluation covered 376,471 impressions with zero invalid
rows. AUC was 0.807110, MRR 0.459442, nDCG@5 0.510626 and nDCG@10 0.560682.
The descriptive 95% interval for the last AUC change was [+0.000134,
+0.000272] by reader and [+0.000115, +0.000292] by half hour. The
day-14 estimate with refreshed history and test-like exposure proportions
was +0.000330. This comparison covers 2,171,753 of the 2,172,737 hidden
majority-new non-pair impressions by cohort counts. It does not use a
hidden test score.

The difference between V26 and V9 on dev with equal refreshed history
was +0.001787. The corresponding result with the original histories
was +0.001778. There is an important sensitivity to list routing. Forcing
the majority-new branch on all non-pair dev impressions gives 0.804546
for V26, up from 0.804311 for V24 but below 0.805323 for V9. This scenario
changes the branch without changing which articles were actually new.
Removing the V10 conditional term alone improved this stress test by
0.001786 but reduced AUC by 0.001056 in the matched evening control.
The V26 archive retains the original V10 term.

```bash
set -e
python scripts/replay_v26.py
python scripts/export_v26.py
python scripts/audit_archive_v15.py v24 v26
python scripts/diagnose_v26.py
python scripts/audit_v10_route_v26.py
python scripts/shift_v10_v26.py
```

For the V10 sensitivity check, the six-epoch conditional fit was moved
back to day 13, using 356,529 lists before 16:00. The AUC change on the
same evening was +0.000113 (reader-clustered 95% interval −0.000220 to
+0.000445). On day 14 the change was +0.000516 over the refreshed
V26 temporal proxy, +0.000564 for its 385,270 majority-new lists, and
+0.000664 for the 134,908 majority-new lists longer than 40. The last
reader-clustered interval was [+0.000569, +0.000760]. This supports
retaining the V10 term in V26. The shifted checkpoint is diagnostic
only. These increments cannot be added to the submitted model's AUC.

The V26 ZIP readback validated all 2,370,727 impression IDs and all
93,115,001 rank positions against the original unlabeled test data.
Relative to V24, 1,427,390 lists changed and 108,337 changed their first
article. A separate array comparison confirmed identical scores on the
497,393 singleton, pair or previously unseen-reader impressions, including
324,675 lists longer than two from readers absent in training.
The local archive is `output/v26/prediction.zip`. Its SHA-256 is
`a9118e0bcc5eb8f380fbd974c276b4581437be08d54dc920d5f3847e2819abc5`.
The official result is pending.

Run `python scripts/bridge_v26.py` after the shift experiment to reproduce
the coverage check and the V9 comparison on day 14. Both proxies use
the same early neural scores, refreshed histories and the V9 article and
reader adjustments. The combined proxy uses the shifted conditional term
along with the V26 temporal corrections. It omits later neural fits and
the full V11 and V12 reader terms. The shared V9 coefficients were fitted
before 17:00 on day 14. The evening comparison excludes these fitting
rows, though this period has been used for model selection.

Across 49,072 majority-new evening impressions the estimated AUC gain
was +0.002746 (reader-clustered 95% interval +0.002267 to +0.003226).
For the 17,566 longer than 40 the gain was +0.001734. The full-day
majority-new comparison was +0.002928, or +0.002828 after weighting by
public test list length, history length and time of day. These are
comparisons between earlier versions of the models. They do not predict
an absolute official result.

### V27 reader preferences for presentation and exposure

Each earlier labeled impression contributes two vectors. The first is the
mean of the clicked items minus the mean of the full candidate list.
The second subtracts the expected feature vector under the frozen day-11
model instead. Multi-click impressions contribute one average. Profiles
use only training days 9–12 for days 13–14 and training days 9–14 for
dev and hidden test. The new features cover the prior model's relative
scores, earlier exposure frequency, reader affinity and headline style.
The per-user sum is divided by the square root of four plus the number
of prior impressions. Missing profiles contribute exactly zero.

Training uses the 356,529 day-13 lists before 16:00 with at least three
candidates. The regularized logistic fit draws eight negatives. Three
interaction networks (2713, 5387, 9067) use seven epochs and sixteen
negatives. The common offset includes the earlier V9 coefficients fitted
on day 14 before 17:00. The full-day comparison therefore includes
calibration rows. The day-14 evening controls exclude these rows.
All periods have been used during development.

Seven of 18 alternatives passed the checks. Index 5 uses the logistic
coefficients for the first 32 behavioral variables at weight 0.85.
The headline style variables and the neural interaction term are absent
from the chosen correction. All comparisons below start from V26.

| Comparison | Mean AUC change |
| --- | ---: |
| Day 14 with shifted V10 | +0.000241 |
| Day 14 majority-new, weighted by test list size, history and time | +0.000248 |
| Day 14 evening, shifted V10 | +0.000073 |
| Day 14 evening, morning calibration | +0.000187 |
| Dev, original histories | +0.000269 |
| Dev, refreshed histories | +0.000255 |

The day-14 gain on lists of length 3–10 was −0.000066. The evening
intervals for the overall AUC changes include zero. Dev gains for one,
two to five, and at least six training impressions were +0.000108,
+0.000184 and +0.000577 respectively. At the selected scale, randomly
reassigning reader profiles within buckets of equal training exposure
count changed dev AUC by −0.000247 against V26. The difference between
the original and permuted profiles was +0.000502.

Independent rank evaluation found 376,471 valid dev impressions.
V27 scored 0.807365 AUC, 0.459957 MRR, 0.511237 nDCG@5 and 0.561237
nDCG@10. Every rank in the hidden archive was validated against the
raw file, covering 2,370,727 impressions and 93,115,001 candidates.
The first item changed on 107,571 rows relative to V26. Scores stayed
identical on all 497,393 rows with at most two candidates or without
a training profile. The local archive is `output/v27/prediction.zip`
with SHA-256 `c18e3f050e6537cb3054a28af67096a9ea7072f04491f47f124c346bf46f9f90`.
No hidden metric is available from this check.

Run in the V26 workspace from the repository root. The new feature files
occupy about 18 GiB on the data disk in `cache_v27`. The three-network
training run peaked at about 11.9 GB of PyTorch allocations.

```bash
set -e
mkdir -p outputs/rerank/v27
python scripts/style_v27.py p12 13 14 p14 15
python scripts/fit_style_v27.py
python scripts/compare_v27.py
python scripts/shuffle_v27.py
python scripts/style_v27.py 16 17 18 19 20 21 22
python scripts/replay_v27.py
python scripts/audit_users_v27.py
python scripts/export_v27.py
python scripts/audit_archive_v15.py v26 v27
```

### V28 earlier offers and missed alternatives

For each of the last twelve training impressions per reader, V28
retains up to three clicked articles that the day-11 model scored
lowest and four skipped articles that it scored highest. It records the
corresponding probabilities under the full earlier offer. Similarity
uses the eight relations from V25. Matches to the identical article are
masked. The profile cutoff is day 12 during temporal development and day
14 during dev inference. Three seeds (2811, 6043, 8707) trained for six
epochs. None of 18 combinations passed V27's checks. The linear
skipped-article adjustment at weight 0.45 improved dev by 0.000119 and
lost 0.000899 on the small majority-new dev subset. No V28 candidate
was promoted.

```bash
set -e
mkdir -p outputs/rerank/v28
python scripts/offers_v28.py 13 14 15
python scripts/fit_offers_v28.py
python scripts/compare_v28.py
```

### V29 to V31 two-item ranking

The earlier margin relies heavily on audience preferences and completed
returns. Among pairs seen 1–10 times previously the old dev accuracy was
0.6622 and the V5 neural model trained through day 11 attained 0.7426.
For pairs with over 200 earlier impressions those numbers reversed
to 0.7750 and 0.6454. These slices had been inspected during development.

V29 blends the neural margin into the earlier margin. A search on days
12 and 13 chose a contribution of 0.4 times 10/(10+n) for n below 50.
Here n counts displays of the same unordered pair strictly before the
current timestamp. V30 trains a logistic model with no intercept on
those days. Features include the preceding audience margins, earlier
completed returns, predicted neural preferences, the previous mean for
this pair, and their interactions with the support count. Reversing the
articles negates the score. Neither rule fits an article identifier.

The dev distribution is particularly skewed. One pair accounts for
8,917 of 20,126 impressions. Both single-rule experiments failed the
initial unconditional normal-interval criterion clustered by pair.
V31 retains the V27 ranking whenever the two decisions differ or a
decision is tied. It tests the agreement rule within the eligible
population and also resamples complete article-pair clusters 20,000
times per day, recomputing the ratio of total gain to impression count
for each bootstrap draw. These additional diagnostics were chosen after
inspection of the earlier scores. They remain descriptive.

| Day | V27 or earlier pair control | V31 pair AUC | Net additional correct decisions |
| --- | ---: | ---: | ---: |
| 12, model fitting | 0.766263 | 0.777873 | 378 |
| 13, model fitting | 0.826548 | 0.833680 | 226 |
| 14 | 0.816529 | 0.825548 | 190 |
| 15, dev | 0.763888 | 0.774073 | 205 |

For V31 the dev normal interval by pair over all two-item impressions
was [−0.000593, +0.020964]. The cluster bootstrap interval for the same
change was [+0.004024, +0.037081]. The eligible-only normal interval
by pair was [+0.038461, +0.099819] on 2,965 rows. Excluding the largest
pair retained 203 of 205 net correct decisions. Dropping any one
pair kept the AUC difference positive on each of the four days.

V31 changed 501 dev rankings. Its full dev ranking file scored
0.807909 AUC, 0.460229 MRR, 0.511438 nDCG@5 and 0.561438 nDCG@10.
On the public hidden-test inputs, 26,414 of 172,717 pair impressions
were eligible. The rules agreed on 24,498 and reversed 3,915 rankings.
Appending the hidden inputs preserved all earlier decisions. No official
score is available from these local checks.

```bash
set -e
mkdir -p outputs/rerank/{v29,v30,v31}
python scripts/pair_review_v29.py
python scripts/route_v29.py
python scripts/robust_pairs_v29.py
python scripts/learn_pairs_v30.py
python scripts/consensus_v31.py
python scripts/replay_v31.py
python -m unittest discover -s tests -p 'test_*v[23]*.py'
python scripts/export_v31.py
python scripts/audit_pairs_v31.py
```

The independent archive comparison found exactly 3,915 pair reversals
and 2,366,812 unchanged impressions. The largest earlier display count
among the reversed pairs was 49. Every ID and rank permutation matched
the expected input format. The local file is `output/v31/prediction.zip`
with SHA-256 `e57b022479c42220222b43848a25efd7382c58aec4c608a865e9ce57d656a25b`.
The command `python scripts/compare_release_v31.py` reproduces the
full-dev comparison with V26 (+0.000800 AUC) and with V9 using identical
history updates (+0.002587). No file was uploaded.

### V32 diagnostic for lists of three to ten articles

`python scripts/exact_slate_v32.py` groups identical unordered candidate
sets, treating timestamp ties as simultaneous. The public hidden data
contain 442,806 lists of this size, including 294,238 with at least ten
strictly earlier observations of the same set. The command
`python scripts/audience_v32.py` compares affinity estimates from earlier
readers against the V27 short-list scores, which V31 leaves intact.
At weight 0.1, a mixture of centered MiniLM, BGE and subcategory affinity
gained 0.000139 AUC on day 14 and 0.000127 on the dev short-list subset.
The dev interval clustered by candidate set was [−0.000036, +0.000291].
This preliminary result does not change the V31 release.

### V33 delayed and second returns

On training days 12–14, with at least 40% overlap among the other
articles on each return, 17.1% of articles missing on both later pages
had been clicked on the first page. The rate was 4.3% when a missing
article reappeared on the second return. This retrospective comparison
motivated two features. One observes a first return after 90 minutes
and within six hours. The other observes a second return within six
hours when the first return occurred within 90 minutes.

The three day-12 estimators (seeds 3301, 7369, 9241) saw 3,330,323
candidate occurrences. At query time the article aggregates exclude
the current reader and every return completed at or after the query.
The rankers fit day 13 before 16:00. None of 24 corrections passed the
cross-period checks. For lists longer than 40, the joint neural correction
at weight 0.20 increased AUC by 0.000142 on day 14 and 0.000087 on dev.
The dev evening change was -0.000109, or -0.000212 with the original
histories. V33 was excluded from the release.

From the existing V31 environment and caches, use fresh experiment
directories. The commands below share the same environment as V33.

```bash
export IP2_STORAGE="${IP2_STORAGE:-$PWD/storage}"
export PYTHONPATH="$IP2_STORAGE/v6_deps:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
mkdir -p outputs/rerank/v33 "$IP2_STORAGE/cache_v33"
python scripts/trace_v33.py
python scripts/returns_v33.py
python scripts/posterior_v33.py
python scripts/aggregate_v33.py 13 14 15
python scripts/rank_v33.py
python scripts/length_v33.py
```

### V34 conditional retention and article score correction

An exploratory training-only diagnostic estimates the residual article
bias using clicks on earlier pages. On day 14 a correction from previous
15-minute buckets improved AUC by 0.021044 on 134,908 majority-new lists
longer than 40. This diagnostic uses true click counts and earlier click
labels. It only writes aggregate statistics. The ranking pipeline has
no dependency on those outputs. The diagnostic is optional.

The released estimator fits the probability that an article is still
present on the next page, separately for clicked and skipped articles.
Three networks (seeds 3401, 5711, 2879) trained on 3,248,941 candidate
occurrences from days 9–11. The input removes the target article from
the overlap, destination width and weighted availability counts. On day
12 the observed retention rates for clicked and skipped items were 20.37%
and 41.51%. The corresponding estimates were 23.44% and 42.81%.

Each return within 90 minutes supplies a log likelihood ratio for the
earlier page. Before and after applying that ratio, a shared intercept
matches the expected number of clicks estimated by V6. The difference
between those two probability vectors feeds a per-article aggregate
with a three-hour exponential decay. Only completed, same-day returns by
other readers with strictly earlier timestamps enter the aggregate.
The source ranking uses an earlier temporal proxy on days 13–14 and the
frozen V31 scores on dev and the hidden week. All inference uses unlabeled
exposure data. It requires chronological access to the impression stream.

The pairwise calibration uses 356,529 training lists and 15,022,777
candidate occurrences from day 13 before 16:00. Five of 24 variants
passed the checks. The selected adjustment is 0.45 times the first
linear component. Lists of one or two articles keep V31 scores exactly.
The selection grid compares against V27, whose longer-list scores equal
V31. The replay and raw-label evaluation below use V31 for all lengths.

| Evaluation | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V31 full dev | 0.807909 | 0.460229 | 0.511438 | 0.561438 |
| V34 full dev | 0.808220 | 0.461009 | 0.512355 | 0.562189 |

The paired dev AUC increase was 0.000311. Its descriptive 95% interval
was [0.000232, 0.000390] by reader and [0.000179, 0.000443] by half-hour.
The day-14 majority-new long-list gain was 0.000384. These periods are
reused for model selection. The later official result is recorded below.

```bash
mkdir -p outputs/rerank/v34 "$IP2_STORAGE/cache_v34"
python scripts/headroom_v34.py  # optional training-label diagnostic
python scripts/retention_v34.py
python scripts/aggregate_v34.py 13 14 15
python scripts/rank_v34.py
python -m unittest discover -s tests -p 'test_*v3[34].py'
python scripts/aggregate_v34.py 16 17 18 19 20 21 22
python scripts/replay_v34.py
python scripts/export_v34.py
python scripts/audit_v34.py
```

The release in `output/v34/prediction.zip` has SHA-256
`944299f4b7ac0e82d3c6bbc436f4680544decf064d8dd50151278b4d541b4b8a`.
The archive audit verified the original order and rank permutations on
2,370,727 impressions and 93,115,001 candidates. Relative to V31, 1,712,152
rows changed order and 96,956 changed the top article. All 172,717
two-item rankings remained identical. Export and verification were local.

### V34 official result and transfer audit

The user reported these official MIND test metrics for V34 on December
27, 2026. The local archive hash matches the record in
`output/v34/official_score.json`. The website receipt and uploaded bytes
were unavailable for independent verification.

| Version | AUC | MRR | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| V9 | 0.7930 | 0.4410 | 0.4849 | 0.5346 |
| V34 | 0.7943 | 0.4424 | 0.4861 | 0.5357 |

The official AUC increased by 0.0013 over V9 and V12. Another 0.0057 is
needed to reach 0.8000. With the same refreshed histories, the measured
V34 gain over V9 on full dev was 0.002898. On the day-14 temporal proxy,
weighting majority-new lists longer than two by test list length, public
history length and time of day gave a gain of 0.003497. That comparison
uses an earlier backbone and covers 2,171,753 of 2,172,737 target
impressions. Both comparisons overestimated the eventual official gain.
The contribution of each component remains unknown. Recompute these
comparisons with `python scripts/official_v34.py`.
