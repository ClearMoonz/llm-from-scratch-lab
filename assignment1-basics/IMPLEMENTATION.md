# A1 实现与运行

依据仓库中 Spring 2026、版本 26.0.3 的作业手册实现。核心组件使用基本张量运算；没有用 PyTorch 自带的 Linear、Embedding、Attention、CrossEntropy 或 AdamW 替代需要实现的组件。参数初始化使用手册允许的 `torch.nn.init.trunc_normal_`。

## 已完成

| 模块 | 文件 | 功能 |
| --- | --- | --- |
| BPE | `cs336_basics/tokenizer.py` | GPT-2 预分词、增量 pair 计数、确定性合并、特殊 token、流式编码、保存与加载 |
| 模型 | `cs336_basics/model.py` | Linear、Embedding、RMSNorm、SiLU/SwiGLU、RoPE、因果多头注意力、Transformer LM |
| 损失 | `cs336_basics/nn_utils.py` | 稳定 softmax、交叉熵、梯度裁剪 |
| 优化 | `cs336_basics/optimizer.py` | 自实现 AdamW、warmup＋cosine 学习率 |
| 数据 | `cs336_basics/data.py` | 从 NumPy/memmap 随机采样输入和右移标签 |
| 检查点 | `cs336_basics/checkpoint.py` | 模型、优化器与步数的保存和加载 |
| 训练 | `cs336_basics/training.py` | 配置、验证、JSONL 日志、数据指纹、随机状态、检查点恢复 |
| 生成 | `cs336_basics/generation.py` | 温度、top-p、贪心解码、EOS、最大生成长度 |
| 命令入口 | `cs336_basics/cli.py` | 数据准备、训练、恢复、生成 |
| 实验 | `cs336_basics/experiments.py` | 学习率、batch size、归一化、位置编码和 FFN 消融 |

`tests/adapters.py` 已连接到上述实现。官方测试断言、测试数据与快照保持原样。另增加 `tests/test_implementation.py` 验证流式分块、分词器序列化、因果性、生成终止、精确恢复训练和配置不一致时的拒绝行为。

## 验证结果

- 官方 48 项：47 passed、1 xfailed。预期失败项为官方标记的非流式编码内存测试。
- 加上 6 项集成测试：**53 passed、1 xfailed**。
- 加上后续 SOM 语料筛选与审阅扩展，整套测试为 **70 passed、1 xfailed**；详见 `SOM_CURATION.md`。
- 新增代码的 Ruff 检查通过。
- 恢复训练与连续训练的模型权重、AdamW moment 状态逐项完全一致，测试使用零容差比较。

## 使用环境

双击工作目录中的 `open-cs336-wsl.cmd`，然后：

```bash
cd assignment1-basics
python -m pytest -q
```

以下命令均在 `assignment1-basics` 目录运行。使用已经激活的 Python，不需要另建环境。

## 快速跑通 CPU 演示

```bash
python -m cs336_basics.demo --output runs/my-demo --steps 300
```

该命令从仓库自带 TinyStories 样本中取 256 篇去重文档，按文档划分 230 篇训练、26 篇验证。BPE 只在训练文本上学习，验证文档不参与分词器训练。它依次准备数据、训练小模型、评估、保存检查点并生成文本，不需要下载完整训练集。

输出目录必须是新目录，避免覆盖现有实验。Windows PowerShell 也可以在工作目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\run-a1-demo.ps1 -Output runs/my-demo
```

本次已运行的结果在 `runs/cpu-demo-final/`：

| 指标 | 结果 |
| --- | --- |
| 参数量 | 172,352 |
| 词表 | 512 |
| 上下文长度 | 64 |
| 层数／维度／注意力头数 | 2／64／4 |
| batch size／训练步数 | 8／300 |
| 训练处理 token 数 | 153,600 |
| 初始验证损失 | 6.3372 |
| 最终验证损失 | 3.5245 |
| 最终验证困惑度 | 33.94 |

- `result.json`：本次结果与实验范围。
- `model/config.json`：完整运行配置和数据指纹。
- `model/metrics.jsonl`：训练与验证日志。
- `model/checkpoint.pt`：模型、优化器、随机状态和迭代次数。
- `generated.txt`：生成样例；文本仍有拼写和语法错误。
- `learning-curves.png`、`learning-curves.svg`：基线与消融学习曲线。

## 使用自己的训练数据

准备独立的训练和验证文本。为获得可比较的结果，应先按文档划分，再训练分词器和编码数据。

```bash
python -m cs336_basics.cli prepare \
  --train-text /path/to/train.txt \
  --valid-text /path/to/valid.txt \
  --vocab-size 512 \
  --output data/my-data

python -m cs336_basics.cli train \
  --data data/my-data \
  --config configs/cpu.json \
  --output runs/my-model
```

准备好的目录包含 `vocab.json`、`merges.json`、`train.bin`、`valid.bin` 和 `metadata.json`。字节 token 使用 base64 JSON 保存；训练数据使用 uint16，较大词表自动切换到 uint32。

模型配置中的 `vocab_size` 必须与准备好的数据一致。语料较小、无法学习到目标词表大小时，实际词表会小于请求大小；以 `metadata.json` 为准。

训练时验证 token 文件的 SHA256，防止修改数据后仍误用原实验记录。CLI 生成也会核对分词器指纹。检查点应来自你信任的本地实验，因为恢复需要读取优化器和随机状态。

## 恢复训练

可以先执行同一配置的前 100 步，再恢复到配置中指定的总步数：

```bash
python -m cs336_basics.cli train \
  --data data/my-data --config configs/cpu.json \
  --output runs/resume-demo --stop-after 100

python -m cs336_basics.cli train \
  --data data/my-data --config configs/cpu.json \
  --output runs/resume-demo \
  --resume runs/resume-demo/checkpoint.pt
```

恢复时保持模型配置、训练配置和数据 manifest 一致；总步数在第一轮就设定。`--stop-after` 用来模拟中断，不会改变学习率调度的总长度。

## 文本生成

```bash
python -m cs336_basics.cli generate \
  --checkpoint runs/cpu-demo-final/model/checkpoint.pt \
  --tokenizer runs/cpu-demo-final/data \
  --prompt 'Once upon a time' \
  --max-new-tokens 256 --temperature 0.8 --top-p 0.9
```

`--temperature 0` 使用贪心解码。达到 EOS 或最大生成 token 数后停止。

## 消融与调参

```bash
python -m cs336_basics.experiments \
  --data runs/cpu-demo-final/data \
  --config configs/cpu.json \
  --output runs/my-ablations \
  --variants baseline no_norm post_norm nope silu
```

也支持 `lr_low`、`lr_high`、`batch_small`、`batch_large`。batch 实验会调整步数，保持相同训练 token 预算；架构比较保持相同数据和 token 预算，但不保证相同 FLOPs。

本次四种 CPU 消融记录在 `runs/cpu-ablations/`，其训练／验证 token 文件与最终基线的 SHA256 一致：

| 配置 | 最终验证损失 | 参数量 |
| --- | --- | --- |
| 基线：Pre-norm＋RoPE＋SwiGLU | 3.5245 | 172,352 |
| 无 RMSNorm | 3.4798 | 172,032 |
| Post-norm | 3.5244 | 172,352 |
| 无 RoPE | 3.5338 | 172,352 |
| SiLU FFN | 3.6273 | 164,160 |

这些是单一随机种子、短上下文、小模型下的流程验证。SiLU 使用手册建议的 `d_ff=4*d_model`，参数量与本次基线近似匹配，但不是完全相等。上述差异不能外推为大模型或完整数据集上的优劣结论。

## 扩大实验

`configs/tinystories-gpu.json` 提供手册建议的模型规模：词表 10000、上下文 256、d_model 512、4 层、16 个头、d_ff 1344，总训练预算 327,680,000 tokens。学习率等参数是起点，需要调参。

完整 TinyStories、OpenWebText 训练、正式学习率／batch 对照、GPU 性能实验及排行榜指标尚未运行；手册中的所有书面问题也不属于本次代码实现结果。当前电脑安装的是 CPU 版 PyTorch，GPU 配置需在具备 GPU 版 PyTorch 的机器上使用。

本次验证覆盖 A1 核心代码和 CPU 训练闭环，不声称达到手册中的 TinyStories 验证损失目标或官方排行榜结果。
