# SOM 语料筛选：实现与结果

这套扩展把 SOM 放在训练文本的筛选阶段，最后用 A1 模型做受控比较。它不改变 Transformer 架构，也不直接赋予聊天能力。

## 本次完成

1. 文档划分、启发式过滤、规范化字符串去重，固定独立验证集。
2. 固定 BGE-small-en 模型版本，生成 384 维文档向量；长文档按 token 分块后加权池化。
3. 仅用训练分区的 1200 篇拟合 PCA32 和 8×8 批量 SOM。
4. 全量训练文档映射，输出 BMU 坐标、量化误差、网格占用与拓扑误差。
5. 同节点及相邻节点的有限候选检索，使用原始 BGE 向量精确复核。
6. 数字、姓名、姓名出现顺序、否定和时间表达的保护规则，以及直接代表匹配。
7. 只应用明确审阅为重复的候选；默认不删除未确认的文本。
8. SOM 均衡采样、同数量随机采样、普通 K-means 对照，复用固定 BPE 和验证 token 文件。
9. 多随机种子 A1 训练、检查点、生成样例、完整日志与审计文件。

本实现使用 PyTorch 批量 SOM，支持 CPU/CUDA。本机验证使用 CPU，没有将 aweSOM 的 GPU SCE 描述为 GPU SOM。

## 实际结果

原始样本含 6458 个非空文档片段，排除不完整尾段后，5812 篇训练、645 篇验证。每个种子均训练 600 步，处理 307,200 个 token，使用种子 42、43、44。

| 数据 | 保留训练文档 | 验证损失均值 ± 种子标准差 |
| --- | ---: | ---: |
| 基线 | 5812 | 3.1388 ± 0.0122 |
| SOM 均衡采样 | 4650 | 3.1407 ± 0.0118 |
| 同数量随机采样 | 4650 | 3.1414 ± 0.0052 |

SOM 均衡采样提高了网格占用熵，但本轮验证损失没有明确改善，和随机采样的差异也很小。网格占用熵不能直接当作真实主题覆盖或模型能力。

SOM 和 K-means 都提出了一对高相似候选。检查正文可见，两篇都是“猫被狗抢走球”的故事，但起因和过程不同；因此不能单凭 0.9429 的余弦值自动删除。最终流程保留该文本。

默认未批准任何语义删除，所以 B/K 与基线数据相同，D 与 SOM 均衡采样相同。程序核对完整配置、随机种子与 token 数据指纹后复用对应检查点，并记录复用来源。这些组不是额外的独立实验。

详细数据、学习曲线与各组结果在 `runs/som-curation-v1/REPORT.md`。初始阈值剔除的探索结果保留在 `runs/som-curation/`，目录内有 `EXPLORATORY_ONLY.md`，不作为推荐的最终筛选结果。

## 开始运行

依赖已经安装到现有 WSL 环境。双击工作目录中的 `open-cs336-wsl.cmd`，进入后：

```bash
cd assignment1-basics
python -m cs336_basics.curation.pipeline --output runs/som-curation-v1 --offline
```

当前完整结果可直接复用；不需要重新下载 BGE 或重新训练已完成模型。运行新配置时选择新目录，例如：

```bash
python -m cs336_basics.curation.pipeline \
  --output runs/som-grid16 \
  --grid 16 --sample-size 2000 \
  --steps 600 --seeds 42 43 44
```

新目录会生成自己的嵌入缓存，首次运行仍需嵌入计算。CPU 嵌入较慢，按长度分批并支持中断续算；不要同时运行多个进程写同一输出目录。

Windows PowerShell 入口：

```powershell
powershell -ExecutionPolicy Bypass -File .\run-som-curation.ps1
```

将依赖重新安装到同一个环境：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-som-curation.ps1
```

本次准确版本记录在工作目录的 `requirements-curation-wsl.lock.txt`，模型版本和实验协议分别记录在结果目录的 `environment.json` 与 `protocol.json`。

## 审阅重复候选

`runs/som-curation-v1/audit/proposed-removals.jsonl` 包含完整候选文本和拟保留代表。`human_duplicate_label` 默认为 `null`：

- `true`：确认两篇内容重复，允许删除候选并保留代表。
- `false`：内容不同，应保留。
- `null`：尚未审阅，应保留。

将审阅文件另存，不要将数值相似度当作标签。统计已审阅候选：

```bash
python -m cs336_basics.curation.review \
  --labels runs/som-curation-v1/audit/proposed-removals.jsonl
```

没有人工标签时精确率保持未知。标注后，在新结果目录应用：

```bash
python -m cs336_basics.curation.pipeline \
  --output runs/som-reviewed \
  --review-labels /path/to/reviewed-proposals.jsonl
```

只有明确为 true 且属于当前语料、当前候选集合的标签会被应用。新目录会保存新的数据和训练结果；原始语料、旧模型保持不变。

另有 `candidate-review.jsonl` 保存真实语料的高相似对供检查，`calibration/calibration.json` 保存 20 对人工编写诊断样例及阈值扫描。诊断样例不是语料人工标注集，不能推出真实误删率。随机抽取的 128 个查询没有符合当前规则的全局重复对，所以本次也无法估计真实候选召回率。

## 使用新的基线模型

```bash
python -m cs336_basics.cli generate \
  --checkpoint runs/som-curation-v1/models/A_baseline/seed-42/checkpoint.pt \
  --tokenizer runs/som-curation-v1/data/A_baseline \
  --prompt 'Once upon a time' --max-new-tokens 100 --seed 43
```

这个模型仍然很小，也没有对话微调。其验证集和旧演示不同，不能直接把本轮的 3.1388 与旧演示的 3.52 当作同一评测上的改善。

## 迁移到 Assignment4

`cs336_basics/curation/` 包含语料、嵌入、SOM、候选检索和审计模块。接入 A4 时，可在已有过滤和 MinHash 去重后构造 `Document`，将保留文本送给 A4 的分词与训练流程。

本次基线是启发式＋规范化字符串去重，没有伪装成已经实现了 A4 的 Common Crawl 或 MinHash 流程。大规模时需分片嵌入、控制候选池并测量漏检率；限制计算量意味着候选搜索是近似的。正式 A4 的配置、限制和评测需单独对齐。

PCA32 本次只保留约 57.8% 方差，SOM 拓扑误差约 0.18。后续可比较更高 PCA 维度、更充分的 SOM 训练及含已标注语义重复的语料，验证效果和召回。
