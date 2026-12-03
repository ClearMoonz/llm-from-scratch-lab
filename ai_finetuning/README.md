# CPU 短英文 AI 问答微调

复用已有 A1 手写 Transformer，实现完整样例、仅答案和结束符参与损失计算的微调，以及 LoRA / RBF-GenLoRA 对照。推理直接逐 token 生成，不使用检索答案替换或强制拒答。

最新主模型质量改进为 `ai-short-english-v3`：1,920 条训练样例、100 条验证、100 条最终测试及 8 条已知回归题。使用同一手写 58 万参数模型进行全参数训练，按验证实际生成优先选权重。训练、数据和验收说明分别见 `fine-tuning-runs/ai-short-english-v3/README.md` 与 `custom-data/ai-short-english-v3/README.md`。只有达到目标并完成内容核对，网页才将 v3 设为默认。下文 v1/v2 和 RBF/OLS 部分保留为历史实验说明。

新增顺序融合尝试 `ai-fusion-v1`：以冻结的 v3 为基座，训练 LoRA 教师，再用 OLS 拟合 RBF 低秩适配器，继续 AdamW 与全量梯度最速下降。最终导出一个合并模型；中间教师不另加网页选项。使用新编写的验证/测试问法，旧 v3 的五个已知失败题明确转为训练和回归内容。配置与阶段记录见 `fine-tuning-runs/ai-fusion-v1/README.md`；只有完整内容验收通过才加入网页菜单，v3 保持默认。

本轮已完成并通过限定范围验收：同一批新题融合版 87/100、原 v3 86/100；已知问题从 8/13 到 13/13。新题有 6 题改善、5 题退步，不能据此宣称稳定优势。完整原始输出与解释见 `fine-tuning-runs/ai-fusion-v1/RESULTS.md`。融合版已加入菜单，原权重和 v3 默认设置保留。

## 已执行的两轮

| 轮次 | 训练样例 | 步数 / 版本 | 适配范围 | 保存目录 |
| --- | ---: | ---: | --- | --- |
| v1 | 96 | 1,200 | 两层注意力的 Q/K/V | `fine-tuning-runs/ai-english-v1/` |
| v2 | 224 | 1,600 | 注意力、前馈及语言模型输出层 | `fine-tuning-runs/ai-english-v2/` |

两轮都从同一份原始 A1 基线权重开始，使用原来的 512 项词表与 64 token 上下文，保留原始权重。每轮内部的所有方法使用相同批大小、seed=42 和样例抽样顺序。v2 同时改了训练问法和适配范围，因此不能把跨轮改善单独归因于 RBF。

v2 数据位于 `custom-data/ai-english-variants-v2/`：保留原有 96 条训练问答，增加 128 条简短改写，例如 `Define ...`、`Explain ...`。只重用训练答案；12 条验证和 12 条测试 JSONL 与原版逐字节一致。原始可编辑语料仍是 `custom-data/ai-english/corpus.jsonl`。

`prepare_variants.py` 的每条改写继承原条目的来源与分组，生成前检查完整样例长度；不适配当前上下文的改写会跳过。新增问法本身属于训练数据，即使它出现在开发观察题中，也不能当作未见题成绩。

## 各版本

- `full`：172,352 个参数全部训练。
- v1 `lora-r8`：6,144 个可训练参数；v2 为 25,088。
- v1 `genlora-r8`：3,840 个可训练参数；v2 为 10,816。
- v1 `genlora-r14`：6,144 个可训练参数，与该轮 LoRA 等参。
- v2 `genlora-r23`：25,216 个可训练参数，比该轮 LoRA 多约 0.5%，用于近似等参对照。

GenLoRA 按 [论文 v3](https://arxiv.org/html/2602.05709v3) 的思路实现：每个矩阵因子有自己的共享隐向量，按组标准化，再用 SiLU 和固定网格高斯 RBF 合成低秩因子。2 组、15 个中心，中心范围 [-3, 3]，带宽为网格间距；B 侧系数零初始化，保留初始基础模型输出。实现对比采用 [LoRA](https://arxiv.org/abs/2106.09685) 作为控制组。

与论文规模实验不同，这里使用小型 CPU 模型、2 组、无 dropout；v2 扩大适配层范围。生成器的非线性不会消除 `B @ A` 的秩上限。不宣称复现论文的性能或优于 LoRA。

## 结果如何读取

本次已完成两轮训练及完整生成对照。全参数与 LoRA 在训练题和新增问法上改善明显；新的应用场景仍不稳定，最终验证/测试答案损失升高，存在过拟合。RBF 版本在不少已见题上也有拼词或答偏，当前作为实验对照保留，建议先使用默认全参数或 LoRA 版本。

每个训练子目录包含：

| 文件 | 含义 |
| --- | --- |
| `config.json` | 模型、数据哈希、优化与适配器配置 |
| `metrics.jsonl` | 训练曲线、验证损失与答案 token 数 |
| `checkpoint.pt` | 验证答案损失最低时的合并权重 |
| `last-merged.pt` | 固定训练预算结束时的合并权重 |
| `adapter.pt` | 验证损失最低时的适配器参数，full 版本没有此文件 |
| `last-adapter.pt` | 最后一步适配器参数 |
| `resume.pt` | 最后保存的训练状态，含优化器和随机状态 |
| `validation-preview.json` | 最低验证损失版本的训练题及验证题生成样例 |
| `summary.json` | 参数量、损失、时间、合并误差和校验值 |

`checkpoint.pt` 与 `last-merged.pt` 用途不同：少量问题上，继续训练可以记住训练题及改写，同时使未见场景的损失升高。网页使用 v2 的 `last-merged.pt`，对应用户要求的相关短英文输出；最低验证损失版本另行保留供对照。这个选择在最终测试生成前确定。不能将训练题答对解释为通用问答能力。

每轮的 `REPORT.md` 和 `generation-comparison.json` 保留所有评估输出，明确区分已见训练题、验证题、测试题和开发观察题。`evaluation.json` 中的损失、重复率、结束符比例均为诊断指标，不是事实正确率。单个随机种子的结果不能支持方法优劣的统计结论。

时间记录包含训练、检查及预览生成，可能受本机其他进程影响，不能直接作为方法速度排名。

## 在网页中使用

双击项目根目录的 `启动聊天网页.cmd`，访问 `http://127.0.0.1:18765`。通过验收后默认选择 **58万 · 短英文主模型 v3**；此前的问答、LoRA、RBF 与故事模型继续保留在菜单中。

本机早期使用 8765，后因 Windows 拒绝绑定该端口，统一使用已验证的 18765。浏览器会话按端口独立保存，原记录仍留在旧地址。

例如输入 `What is LoRA?`、`Explain LoRA.`、`What does RBF stand for?`。这些问法已经出现在训练中。问答模型使用 `User: 问题\nAssistant:` 格式，逐题回答；网页与离线生成使用同一个已训练模型。问答和故事模式的生成设置分开保存，默认问答采用确定性生成、最多新增 64 token。

## 重新运行与恢复

以下命令在项目根目录的 PowerShell 中执行。重新训练应使用新的实验目录：

```powershell
.\.venv\Scripts\python.exe -m ai_finetuning.run_suite `
  --steps 1600 --targets all `
  --corpus .\custom-data\ai-english-variants-v2 `
  --output .\fine-tuning-runs\ai-english-new-run
```

如某个任务在 1,600 步以前中断，用相同的数据与设置恢复，例如：

```powershell
.\.venv\Scripts\python.exe -m ai_finetuning.train `
  --method genlora --rank 23 --targets all --steps 1600 `
  --corpus .\custom-data\ai-english-variants-v2 `
  --output .\fine-tuning-runs\ai-english-v2\genlora-r23 `
  --resume .\fine-tuning-runs\ai-english-v2\genlora-r23\resume.pt
```

恢复会检查基础权重、分词器、训练/验证数据及配置一致；已经达到总步数的任务不会重新训练。`--base` 是新的权重初始化入口，与严格恢复不同，可指定同构模型的合并 checkpoint，从新的实验目录开始另一项训练。

重新导出训练问法时，指定新的数据目录：

```powershell
.\.venv\Scripts\python.exe -m ai_finetuning.prepare_variants `
  --output .\custom-data\ai-english-variants-new
```

生成完整对照报告：

```powershell
.\.venv\Scripts\python.exe -m ai_finetuning.evaluate `
  --run .\fine-tuning-runs\ai-english-v2 --checkpoint last-merged.pt
```

备份时保留本包、原始 A1 代码、相关数据、分词器、基础 checkpoint 和实验目录。合并权重可直接推理；单独适配器还依赖同一份基础权重。迁移到不同操作系统时重建 Python 环境，不复制 Windows `.venv`。

## 扩容后的基础模型

新增 `pretrain.py`，可从随机权重训练 578,400 参数、128 token 上下文的模型，也支持严格恢复和同构权重初始化。数据混合、训练预算、四个微调分支及可复制命令见 `training-runs/expanded-580k-v1/README.md`。

`run_suite.py` 现在接受 `--base`、`--tokenizer`、`--full-lr`、`--adapter-lr`、`--threads`，根据实际模型结构计算与 LoRA 接近的 RBF 参数预算，并支持 `--resume-suite`。`evaluate.py` 读取每个权重自己的结构，允许用 `--reference-run` 加入历史版本；不再假定所有模型都是 17 万参数、64 token。

基础模型大小、训练量、混合语料和上下文一起改变，本轮与旧版的比较不能单独证明某一种适配器更好。新版本使用独立目录，旧权重保持原样。

## RBF 的 OLS 与最速下降实验

新增 `rbf_ols.py`、`descent.py`、`rbf_experiment.py`、`evaluate_rbf.py`。完整配置、训练结果及原始输出保存在 `fine-tuning-runs/rbf-ols-580k-v1/`，以该目录实际生成的报告为准。

三组为原始 RBF 初始化 + AdamW、LoRA 教师 OLS 初始化 + AdamW、同样的 OLS 初始化 + 最速下降。均使用 23,136 个可训练参数、224 条训练问答及 80 次全量梯度更新。微批只用于控制内存；每次梯度覆盖全部训练答案 token，按 token 数加权。为使优化方案的对照清楚，本轮 AdamW 两组也采用全量梯度，不复用历史小批训练结果作为公平基线。

OLS 同时包含两个环节：多输出**正交最小二乘**按解释能量挑选高斯基函数，再用**普通最小二乘**求线性系数。拟合目标是原 LoRA 的 A/B 矩阵，不是英文答案。保留 SiLU 基函数，隐变量不参与这一步拟合；随后交叉熵微调会更新隐变量与系数，中心与宽度固定。

两组 OLS 共享相同的初始化张量；教师来自先前训练的 LoRA，只使用同一训练/验证划分。教师训练成本单列，不能把教师知识迁移带来的变化全归于 OLS。SVD 求解使用 `rcond=1e-3` 截断较小奇异值，避免近似线性相关基函数导致数值失控；拟合误差单独记录。

最速下降使用负全量梯度与 Armijo 回溯搜索，拒绝的步长会恢复权重。它没有动量、梯度裁剪或 AdamW 的自适应缩放。搜索额外消耗的前向轮数单独记录，因此相同反向传播预算不表示相同总计算量。

在项目根目录运行（已有结果需使用新的输出目录）：

```powershell
& .\.venv\Scripts\python.exe -m ai_finetuning.rbf_experiment `
  --output .\fine-tuning-runs\rbf-ols-new-run
& .\.venv\Scripts\python.exe -m ai_finetuning.evaluate_rbf `
  --run .\fine-tuning-runs\rbf-ols-new-run
```

训练中断后，用原配置加入 `--resume-suite`。它会核对数据、代码、教师及基础权重哈希；完成的分支检查导出文件后跳过，未完成的分支从最近一次持久化状态恢复。示例：

```powershell
& .\.venv\Scripts\python.exe -m ai_finetuning.rbf_experiment `
  --output .\fine-tuning-runs\rbf-ols-new-run --resume-suite
```

每个分支保存验证损失最低的 `checkpoint.pt` 和固定预算结束的 `last-merged.pt`，以及相应适配器、恢复状态和逐步指标。选中的中心会随适配器保存；旧固定中心适配器的格式保持兼容。网页提供三个实验选项，使用固定预算版本，原默认模型继续保留。

这是一组 CPU 单随机种子教学实验。已有验证/测试问答在先前轮次评估过；本轮另外固定了 12 条新措辞观察题，未用于训练或选择。损失、严格匹配和结束符比例均不等同于通用问答正确率。
