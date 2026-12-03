# LLM from Scratch Lab

**English** · [简体中文](README.zh-CN.md)

Train a byte-level BPE tokenizer and a decoder-only Transformer on a CPU, fine-tune the model for short English answers, and watch it generate tokens in a local browser. The project builds on Stanford CS336 Assignment 1 and adds low-rank adaptation and cross-layer Hopfield attention experiments.

## What you can run

| Module | What it does |
| --- | --- |
| Tokenizer and model | Trains a byte-level BPE vocabulary and a PyTorch Transformer with causal multi-head attention, RoPE, RMSNorm, and SwiGLU. The training loop uses cross-entropy and AdamW, evaluates on held-out data, and supports checkpointing and resuming. |
| Short-answer fine-tuning | Fine-tunes all model parameters on short English answers covering 27 introductory AI concepts and common expressions. |
| Adapter experiments | Compares full fine-tuning, LoRA, and GenLoRA adapters based on radial basis functions (RBFs). It also explores ordinary least squares (OLS) initialization followed by AdamW or steepest descent. |
| Attention experiments | Compares standard and cross-layer Hopfield attention at the same parameter count, with the same data and number of training steps. Records validation loss and representation statistics. |
| Local inference | Loads local weights and the matching tokenizer. The browser interface streams tokens, lets you stop generation and switch models, and supports conversation export. The interface uses Chinese labels and the models generate English text. |

## Recorded results

| Experiment | Result |
| --- | --- |
| TinyStories continuation | 172,352 parameters. Validation cross-entropy fell from **6.3372 to 3.5245** over 300 CPU training steps. |
| Short English AI Q&A v3 | 578,400 parameters with a 128-token context. **95 of 100** held-out rephrasings of covered topics and expressions passed an answer-by-answer content check. |
| 16-layer attention comparison | After 3,000 training steps per model, story validation cross-entropy was **1.9560** for standard attention and **2.0290** for cross-layer Hopfield attention. |

Here is one recorded response from the short-answer model.

| Prompt | Model output |
| --- | --- |
| `what is lora` | LoRA trains low-rank weight updates while base weights stay fixed. |

## Quick start on Windows

The CPU demo includes [256 TinyStories samples](assignment1-basics/tests/fixtures/README.md). Course-wide tests and other experiments require their own data and checkpoints.

From the repository root, create a Python 3.12 environment in PowerShell and install the demo dependencies.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0" "numpy>=2.4" "regex>=2026.3.32"
~~~

Train the story continuation model.

~~~powershell
Set-Location .\assignment1-basics
..\.venv\Scripts\python.exe -m cs336_basics.demo --output runs/cpu-demo-final --steps 300
Set-Location ..
~~~

Training produces a tokenizer, model checkpoints, and a sample continuation in `assignment1-basics/runs/cpu-demo-final/generated.txt`. Once the demo checkpoint exists, start the local web interface.

~~~powershell
.\.venv\Scripts\python.exe .\chat-web\server.py --open-browser
~~~

Open the [local chat page](http://127.0.0.1:18765), select **A1 · 初始 Demo**, and enter `Once upon a time`. To try the short-answer model, use its corresponding fine-tuned weights.

## Code tour

| Directory | Entry point |
| --- | --- |
| `assignment1-basics/` | [BPE, Transformer, training, sampling, and checkpoint recovery](assignment1-basics/IMPLEMENTATION.md) |
| `ai_finetuning/` | [Q&A data preparation, full fine-tuning, LoRA, RBF, and OLS experiments](ai_finetuning/README.md) |
| `hopfield_experiments/` | [Cross-layer attention, paired training, and diagnostics](hopfield_experiments/README.md) |
| `chat-web/` | [Local inference server and browser interface](chat-web/README.md) |

The base implementation follows Assignment 1 of [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/).
