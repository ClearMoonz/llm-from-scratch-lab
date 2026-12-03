# 语言模型从零实现与微调

[English](README.md) · **简体中文**

用 PyTorch 从零实现 BPE 分词器和 decoder-only Transformer，在 CPU 上完成模型训练、英文续写、短英文问答微调，并用本地网页体验逐 token 生成。项目从 Stanford CS336 Assignment 1 的基础实现出发，扩展了低秩微调和跨层注意力实验。

## 项目内容

| 模块 | 实现内容 |
| --- | --- |
| 分词与训练 | 用字节级 BPE 训练词表，实现因果多头注意力、RoPE、RMSNorm、SwiGLU、交叉熵和 AdamW，支持验证、保存检查点与断点续训。 |
| 问答微调 | 用全参数微调训练短英文问答，覆盖 27 个 AI 基础概念和常用表达。 |
| 适配器实验 | 对比全参数微调、LoRA 和基于径向基函数（RBF）的 GenLoRA 适配器；尝试用普通最小二乘（OLS）初始化 RBF 适配器，再用 AdamW 或最速下降优化。 |
| 注意力实验 | 在相同模型参数量、数据与训练步数下，比较标准注意力和跨层 Hopfield 注意力，并记录验证损失和表示统计。 |
| 本地网页推理 | 直接加载本地权重和对应分词器，逐 token 生成英文文本。网页支持流式显示、停止生成、模型切换和会话导出，推理全程在本机完成。 |

## 实验结果

| 实验 | 结果 |
| --- | --- |
| TinyStories 英文续写 | 172,352 参数，CPU 训练 300 步，验证交叉熵从 6.3372 降到 3.5245。 |
| 短英文 AI 问答 v3 | 578,400 参数，128 token 上下文。对训练涉及的 AI 基础概念和常用表达，用 100 条留出的改写问法测试，95 条经逐条内容核对通过。 |
| 16 层 Hopfield 注意力 | 两组各训练 3,000 步，标准组的故事验证交叉熵为 1.9560，Hopfield 组为 2.0290。 |

下面这条回答来自短英文问答 v3 的实际输出。

| 输入 | 模型输出 |
| --- | --- |
| `what is lora` | LoRA trains low-rank weight updates while base weights stay fixed. |

## 快速开始

发布版包含源码、实验说明和 CPU 演示所用的 [256 篇 TinyStories 样本](assignment1-basics/tests/fixtures/README.md)。完整课程测试和其他实验需要单独准备数据及模型权重。

以下命令以 Windows PowerShell 和 Python 3.12 为例。在项目根目录创建虚拟环境并安装演示所需的依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0" "numpy>=2.4" "regex>=2026.3.32"
```

用项目中的 TinyStories 样本训练一个英文续写模型。首次运行会生成分词器和模型检查点，并把一条续写示例写入 `assignment1-basics/runs/cpu-demo-final/generated.txt`。

```powershell
Set-Location .\assignment1-basics
..\.venv\Scripts\python.exe -m cs336_basics.demo --output runs/cpu-demo-final --steps 300
Set-Location ..
```

训练完成后，在项目根目录启动网页。如果已生成该目录下的检查点，可以直接启动。

```powershell
.\.venv\Scripts\python.exe .\chat-web\server.py --open-browser
```

打开 [本地聊天页](http://127.0.0.1:18765)，选择 **A1 · 初始 Demo**，输入 `Once upon a time` 试试英文续写。使用短英文问答模型时需要对应的微调权重。

## 代码入口

| 目录 | 说明 |
| --- | --- |
| [`assignment1-basics/`](assignment1-basics/IMPLEMENTATION.md) | BPE、Transformer、训练、采样和断点恢复。 |
| [`ai_finetuning/`](ai_finetuning/README.md) | 问答语料准备、全参数微调、LoRA、RBF 和 OLS 实验。 |
| [`hopfield_experiments/`](hopfield_experiments/README.md) | 跨层注意力实现、对照训练和诊断。 |
| [`chat-web/`](chat-web/README.md) | 本地推理服务与聊天网页。 |

基础实现依据 [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 的 Assignment 1。
