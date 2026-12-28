# MIND-IP2 · V34

MIND-large 个性化新闻推荐研究代码，基于 [RecSys25-IP2](https://github.com/wylapp/RecSys25-IP2) 扩展至 V34。仓库沿用 V9 的 URL。保留上游 Apache-2.0 许可证与源文件署名。上游 IP2 的论文结果与本文扩展结果应分别引用。

**本次发布包含截至 V34 的源码、配置、测试和复现文档。** 数据集、缓存、预测和模型权重均未提交到 Git。已有的权重下载仅覆盖 V9 及其上游模型。复现 V34 还需重建缓存并训练后续分支。

## V9 权重下载

已训练的 V9 集成及必需上游权重通过 [GitHub Releases](https://github.com/lsylsylove/MIND-IP2-V9/releases/tag/v9-weights) 单独分发。下载并在工程根目录解压，按附件 SHA-256 核对完整性。权重包不含数据集和逐曝光缓存，仍需完成下面的数据准备与缓存重建。

## 历史实验结果

|版本|官方 AUC|MRR|nDCG@5|nDCG@10|
|---|---:|---:|---:|---:|
|V2|0.7597|0.4103|0.4511|0.5030|
|V4|0.7730|0.4228|0.4642|0.5148|
|V5|0.7740|0.4246|0.4663|0.5167|
|V9|0.7930|0.4410|0.4849|0.5346|
|V12|0.7930|—|—|—|
|**V34**|**0.7943**|**0.4424**|**0.4861**|**0.5357**|

官方分数由实验提交者反馈。V12 仅有 AUC 记录。V34 在 376,471 条开发集曝光上的 AUC 为 0.808220，MRR 为 0.461009，nDCG@5 为 0.512355，nDCG@10 为 0.562189。相对 V9，开发集 AUC 提高 0.004301，官方 AUC 提高 0.0013。开发集参与模型选择。跨设备或重新训练可能产生不同结果。

## 代码结构

- main.py、src/ 包含 IP2、列表排序网络、损失与 C++/CUDA 特征实现。
- scripts/ 包含数据准备、编码、训练、特征构建、评估与导出。
- tests/ 包含原工程已有检查。
- docs/EXPERIMENTS.md 保存截至 V34 的详细研究流程与命令，其中诊断分支属于可选实验。

先解压或克隆本仓库，进入项目根目录，再按下面步骤安装环境、迁移路径和准备数据。历史脚本保留固定目录依赖，迁移工具会把占位路径替换为你的目录。

## 依赖安装

原环境为 Python 3.10、PyTorch 2.8.0+cu128、Transformers 4.30.2、NumPy 1.26.4、LightGBM 4.6.0。沿用 requirements-v9.txt 中的基础依赖。

```bash
conda create -n ip2-v9 python=3.10 -y
conda activate ip2-v9
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-v9.txt
python -m pip check
export IP2_PYTHON="$(command -v python)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD"
```

需要 g++（C++17/OpenMP）、nvcc、curl、unzip、flock、Git。原树模型 CUDA 评估使用 CUDA 12.9 nvcc，可通过 IP2_NVCC 指定。attrdict3 提供 from attrdict import AttrDict。

## 路径配置及数据放置

所有命令从解压后的项目根目录运行。原代码含 S2 绝对路径。请先执行提供的迁移工具，再准备数据。

```bash
export IP2_STORAGE="$PWD/storage"
python scripts/configure_release.py --storage "$IP2_STORAGE"
bash scripts/prepare_mind_large.sh
bash scripts/prepare_official_test.sh
```

迁移工具只修改解压工程中的路径和默认 Python。改动代码后，原冻结选择文件中的代码哈希需要重新生成，不能用历史导出记录直接跳过校验。请保留原始 ZIP。

```text
storage/data/MIND_large/train/          MINDlarge_train.zip 解压内容
storage/data/MIND_large/test/           MINDlarge_dev.zip 解压内容，有标签
storage/data/MIND_large/official_test/  MINDlarge_test.zip 解压内容，无标签
storage/models/bert-base-uncased/
storage/models/bge-large-en-v1.5/
```

各切分保留归档内全部文件，至少包含 news.tsv、behaviors.tsv，训练还包含 entity_embedding.vec 等文件。遵守 MIND 的 Microsoft Research License。工程中的 test 实际是官方开发集。

通用预训练模型需自行准备。MiniLM 使用 sentence-transformers/all-MiniLM-L6-v2，revision 为 1110a243fdf4706b3f48f1d95db1a4f5529b4d41。BGE 使用 BAAI/bge-large-en-v1.5，revision 为 d4aa6901d3a41ba39fb536a557fa166f842b0e09。MiniLM 默认从 Hugging Face 本地缓存读取，也可用 encode_mind.py --encoder 指定，BGE 用 encode_bge.py --encoder 指定。

## 数据处理与上游训练

src/preprocess.py 从训练新闻构建类别、子类别、实体映射并处理行为。所有切分共享同一映射，不可逐切分重新拟合。映射未打包，需要通过主训练入口生成并核对与历史编码器的兼容性。IP2 从头训练示例如下，必须使用新的运行目录。

```bash
bash scripts/run_mind_large.sh config.paper_mind_large.yaml
for split in train test official_test; do
  python scripts/cache_mind.py "$split"
done
python scripts/encode_mind.py --run outputs/mind_large_bert/seed42
python scripts/encode_bge.py
python scripts/build_exposure.py
python scripts/build_exposure.py --kind audience
python scripts/build_exposure.py --kind coexposure
python scripts/build_affinity.py
python scripts/build_exposure.py --kind neighbors
python scripts/build_exposure.py --kind containment
```

cache_mind.py 保留曝光及候选顺序。示例使用重新训练得到的 IP2 编码器。历史成绩使用适配权重，复现该分支还需按详细文档完成适配训练，再通过 --run 指定该运行目录。时间特征仅使用更早曝光，同时间戳先统一打分再更新。V7–V9 依赖早期模型的预测先验，需要逐阶段重建。

上述基础命令尚不足以运行 V9。完整 V1–V8 的特征、训练和选择命令见 docs/EXPERIMENTS.md 的 Full-impression、V4、V5、V6、V7、V8 各节。其中明确标注的诊断实验可按需运行。重建时不要把已有权重目录作为新训练输出，脚本会拒绝覆盖。

## V9 训练

完成 V6–V8 缓存、先验分数与校准特征后运行以下命令。请在尚无 outputs/rerank/v9 的新工程中建立输出目录。下游脚本使用固定目录名，须保持一致。

```bash
mkdir -p outputs/rerank/v9
python scripts/profiles_v9.py
python scripts/reader_response_v9.py
python scripts/reader_response_v9.py --hidden
python scripts/fusion_v9.py --readers --run fusion --epochs 4 --seed 119 --lr 0.00065 --batch 3072 --budget 230000
python scripts/past_clicks_v9.py
python scripts/fit_v9.py
```

V9 每轮使用 1,278,076 次曝光，训练范围为 12–14 日且候选至少三篇。学习率每轮乘 0.8，dropout 0.4，EMA 0.97，梯度范数上限 1.0。按三篇及以上列表验证 AUC 选择神经分支。IP2 种子 42、V9 种子 119、树模型常用种子 1729、个人校正抽样种子 7301。其他分支的精确种子和训练配置见各自 config.json。

可选对照命令为 python scripts/fusion_v9.py --run control，之后执行 python scripts/evaluate_v9.py fusion control。

## 预测与导出

所有预测均依赖数据缓存。历史 selection.json 为历史参数和完整性记录，其中引用的预测数组没有打包。新路径或重训后须重建各阶段预测、选择与导出记录，使用新输出目录，不能绕过哈希检查。通用网络分数入口为 cache_ranker.py，V8 为 predict_v8.py，V9 扩展网络为 predict_v9.py。

完整历史流水线末段如下。

```bash
python scripts/export_v9.py select
python scripts/export_v9.py test
python scripts/compare_exports.py outputs/rerank/v8_selected/recheck outputs/rerank/v9_selected/recheck
python scripts/audit_shift.py outputs/rerank/v8_selected/recheck outputs/rerank/v9_selected/recheck
python scripts/audit_v9.py
python scripts/predict_v9.py known
python scripts/predict_v9.py fusion
python scripts/export_v9.py official_test
```

test 导出先对照原始开发标签独立评估排名。official_test 导出生成 output/v9/prediction.zip，根目录仅包含 prediction.txt，每条曝光按原候选顺序写名次。脚本只生成本地文件，官方分数需自行上传比赛网站获取。

历史冻结权重恢复时，必须重建各分支 dev.npy 等数组。历史 predict_v9.py 含与保存开发数组逐元素比对，因此清空所有缓存后的恢复并非一条命令即可完成的独立推理流程。按详细文档先恢复上游产物，再运行末段导出。

## 从 V9 继续到 V34

V34 沿用 V31 的单篇和双篇结果，对三篇及以上列表增加文章分数校正。系统只汇总发生在当前请求之前、由其他读者完成的同日回访。推断需要按时间读取无标签曝光流。单条无状态请求无法提供全部特征。

按 [实验记录](docs/EXPERIMENTS.md) 中的各阶段命令重建依赖。版本编号包含诊断实验，部分脚本会读取前序实验生成的中间数组。先执行上文的路径迁移，并在每个新终端恢复 IP2_STORAGE、PYTHONPATH 和 Python 环境。开发集在工程内命名为 test，官方隐藏测试集为 official_test。

1. 以 V9 的冻结分数为起点，完成 V10–V12 的相似列表、协同反馈和历史更新，构建 V13 时间切分对照。
2. 完成 V14–V16 的回访校正、V21 的分组校准及 V22–V24 的重新评估，按记录重建 V25–V27 的兴趣和展示偏好特征。V24 从 V21 分支继续。
3. 按 V29–V31 章节训练两项双候选规则、重放并导出 V31。保留 V31 的选择文件、分数和提交包，用于后续逐行核验。V33 提供了 V34 复用的聚合代码。
4. V34 用 9 至 11 日数据训练条件留存模型，随机种子为 3401、5711、2879。第 12 日检查留存率，第 13 日 16 时前的样本用于成对校准。完成前序步骤后，在项目根目录执行以下命令。

```bash
set -e
export IP2_STORAGE="${IP2_STORAGE:-$PWD/storage}"
export PYTHONPATH="$PWD:$IP2_STORAGE/v6_deps:${PYTHONPATH:-}"
mkdir -p outputs/rerank/v34 "$IP2_STORAGE/cache_v34"
python scripts/retention_v34.py
python scripts/aggregate_v34.py 13 14 15
python scripts/rank_v34.py
python -m unittest discover -s tests -p 'test_*v3[34].py'
python scripts/aggregate_v34.py 16 17 18 19 20 21 22
python scripts/replay_v34.py
python scripts/export_v34.py
python scripts/audit_v34.py
```

历史配置在 24 个候选中选择第一个线性分量，截断至 ±0.45 后乘 0.45。重放脚本会核验选择结果、文件摘要及双候选顺序。若重训结果未通过检查，应比较各阶段的模型和输入，保留检查以防混用缓存。输出为 `output/v34/prediction.zip`，包含一个 `prediction.txt`。历史导出覆盖 2,370,727 条曝光与 93,115,001 个候选。

`scripts/official_v34.py` 是可选的历史成绩分析，需要自行提供 V9、V12、V34 对应的本地提交包和官方反馈记录（各版本目录下的 `official_score.json`，含 source、submission_sha256、auc 字段，source 为 user_report）。该脚本不会访问比赛网站。训练和导出均不依赖官方成绩文件。

## 硬件和运行时间

原实验使用单张 NVIDIA RTX PRO 6000 Blackwell Workstation Edition，显存 97,887 MiB，CPU Intel Xeon Gold 5318Y，24 物理核/48 线程，内存约 125 GiB，Ubuntu 22.04.5。采用 BF16、TF32 matmul。V9 峰值预留显存约 93.73 GiB。48 GB 设备需降低 batch 与候选预算，训练速度和数值可能变化。

V9 融合网络四轮分别耗时约 43.96、44.37、44.93、45.18 秒，合计约 178 秒，包含每轮验证。这不包含数据处理、新闻编码、V1–V8、时间特征构建及正式测试导出。没有统一端到端计时记录，不能据此估计完整重建只需三分钟。最初基础缓存约 18 GiB，扩展多种时间特征后需数十至上百 GiB 存储空间。

## 交付核验范围

公开包已检查 Python 语法、包内本地模块引用、Shell 语法及 ZIP 完整性。没有在空缓存新环境重跑完整训练及预测。本工程含原研究流程的固定目录与缓存依赖，迁移后须按文档重建。跨 GPU 架构、BF16 归约及重训均可能导致分数或文件摘要变化，V34 官方 AUC 0.7943 为历史提交结果。
