# Hopfield attention workflow pilot

独立于现有网页模型的 CPU 实验。复用 A1 的基础层和已有冻结语料，比较 4 / 8 层标准注意力与 Hopfield 注意力；每组随机初始化训练 500 步。

本轮不加载旧的聊天模型，不使用 LoRA / RBF / OLS，也不覆盖它们的权重。它检查的是注意力结构的作用。

## 入口

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m hopfield_experiments.run_pilot
```

默认输出为 `training-runs/hopfield-pilot-v1`。目录已有结果时，使用 `--resume` 校验并复用结果。更改预算、结构或数据时指定新的 `--output`，保留本次记录。

自动检查：

```powershell
.\.venv\Scripts\python.exe -m pytest hopfield_experiments/tests -q --basetemp .cache/pytest-hopfield
```

图表使用已安装 matplotlib 的 Anaconda Python 生成；绘图进程不加载 PyTorch：

```powershell
& "D:\program\anaconda\python.exe" -m hopfield_experiments.report --run training-runs/hopfield-pilot-v1
```

## 代码位置

| 文件 | 用途 |
|---|---|
| `model.py` | logits 的跨层 EMA、注意力内部加权直连、一次前向内的状态传递 |
| `diagnostics.py` | 逐序列的有效秩、稳定秩、中心化残差比、余弦分布 |
| `mechanism.py` | 无训练的深层纯注意力探针，包含 EMA 与内部直连的分别消融 |
| `train.py` | 单组训练、固定窗口验证、末步与最佳权重、断点恢复 |
| `run_pilot.py` | 冻结计划、共享初始化、独立进程运行、公平性与旧权重核验 |
| `report.py` | 根据实际 JSON 生成中文报告、CSV 和 PNG / SVG 图表 |
| `verify_results.py` | 重新加载末步权重，复算固定验证窗口，并核验源文件、数据和旧权重 |

## 方法边界

参考 [Masumura 与 Taki 原文](https://arxiv.org/html/2511.20698v1)。`beta` 对应论文的 `alpha-prime`，作用于 softmax 之前的分数；`alpha` 作用于注意力模块内部的直连。完整 Transformer 的外部残差保留。首层设 `H1=S1` 是项目中明确记录的初始化约定。

状态不包含因果遮罩产生的负无穷值，不做 detach，也不保存在模型属性里；每次前向重新开始。标准组和 Hopfield 组的可训练参数数量相同。

输入路径是：token → 词嵌入 → RMSNorm → Q/K/V 与 RoPE → 原始分数与上一层状态的 EMA → 因果遮罩与 softmax → V 聚合与输出投影 → 内部加权直连 → 外部残差与 FFN。文本表示和注意力分数状态一起进入下一层。核心阅读位置是 `model.py` 的 `accumulate_scores`、`hopfield_attention` 和 `HopfieldTransformerLM.forward`。

默认预算仅有一个训练种子和验证集；纯注意力探针有三个初始化种子。该流程可以检查因果性、数值一致性、数据配对和诊断现象，不能单凭它宣布论文结论得到完整复现。

实验结果摘要见[项目首页](../README.zh-CN.md#实验结果)。
