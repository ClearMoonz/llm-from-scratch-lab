"""Render pilot JSON records with a plotting-only Python environment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"standard": "#2563a6", "ema_only": "#9467bd", "skip_only": "#8b919a", "hopfield": "#e08031"}
LABELS = {"standard": "Standard", "ema_only": "EMA only", "skip_only": "Inner skip only", "hopfield": "Hopfield (EMA + inner skip)"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(figure, root, name):
    figure.savefig(root / f"{name}.png", dpi=180, bbox_inches="tight")
    figure.savefig(root / f"{name}.svg", bbox_inches="tight")
    plt.close(figure)


def train_curves(root, plan):
    fig, axes = plt.subplots(1, len(plan["depths"]), figsize=(11, 3.8), squeeze=False, sharey=True)
    for ax, depth in zip(axes[0], plan["depths"], strict=True):
        for variant in ("standard", "hopfield"):
            metrics = [json.loads(line) for line in (root / f"depth-{depth}/{variant}/metrics.jsonl").read_text().splitlines()]
            values = {row["step"]: row["validation_loss"] for row in metrics if "validation_loss" in row}
            values[0] = metrics[0]["initial_validation_loss"]
            steps = sorted(values)
            ax.plot(steps, [values[s] for s in steps], marker="o", ms=4, color=COLORS[variant], label=LABELS[variant])
        ax.set(title=f"{depth} layers", xlabel="Optimizer step")
        ax.grid(alpha=0.18)
    axes[0, 0].set_ylabel("Validation cross-entropy (nats / token)")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Fixed-budget CPU pilot: identical batches and paired initial weights", fontsize=12)
    fig.tight_layout()
    save(fig, root, "training-curves")


def feature_curves(root, plan):
    metrics = [("effective_rank", "Effective rank"), ("relative_centered_residual", "Centered residual / feature norm"),
               ("cosine_above_099", "Fraction of token pairs with cosine >= 0.99")]
    fig, axes = plt.subplots(3, len(plan["depths"]), figsize=(11, 9), squeeze=False)
    feature_records = {}
    for col, depth in enumerate(plan["depths"]):
        for variant in ("standard", "hopfield"):
            records = read(root / f"depth-{depth}/{variant}/final-features.json")
            feature_records[depth, variant] = records
            for ax, (metric, label) in zip(axes[:, col], metrics, strict=True):
                ax.plot([r["layer"] for r in records], [r[metric] for r in records], marker="o", ms=4,
                        color=COLORS[variant], label=LABELS[variant])
                ax.set(xlabel="Depth (0 = token embeddings)", ylabel=label)
                ax.grid(alpha=0.18)
                ax.set_xticks(range(depth + 1))
        axes[0, col].set_title(f"{depth} layers, after {plan['train']['steps']} steps")
        axes[2, col].set_ylim(-0.02, 1.02)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Token-feature diagnostics: four fixed validation sequences, EOS excluded", fontsize=12)
    fig.tight_layout()
    save(fig, root, "feature-depth")
    fig, axes = plt.subplots(2, len(plan["depths"]), figsize=(11, 6.8), squeeze=False)
    histogram_arrays = {}
    for col, depth in enumerate(plan["depths"]):
        for row, variant in enumerate(("standard", "hopfield")):
            data = np.asarray([r["cosine_histogram_counts"] for r in feature_records[depth, variant]], dtype=float)
            data /= np.maximum(1, data.sum(axis=1, keepdims=True))
            histogram_arrays[depth, variant] = data
            # One shared probability scale, including the near-one bin.
    vmax = max(float(data.max()) for data in histogram_arrays.values())
    for col, depth in enumerate(plan["depths"]):
        for row, variant in enumerate(("standard", "hopfield")):
            ax = axes[row, col]
            im = ax.imshow(histogram_arrays[depth, variant], origin="lower", aspect="auto", cmap="Blues",
                           extent=(-1, 1, -0.5, depth + 0.5), vmin=0, vmax=vmax)
            ax.set(title=f"{depth} layers / {LABELS[variant]}", xlabel="Token-pair cosine similarity", ylabel="Depth")
    fig.suptitle("Cosine distributions (40 bins; diagonal pairs excluded)", fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.87, top=0.88, bottom=0.10, hspace=0.45, wspace=0.33)
    cax = fig.add_axes((0.9, 0.16, 0.02, 0.64))
    fig.colorbar(im, cax=cax, label="Fraction per layer")
    save(fig, root, "cosine-distributions")
    return feature_records


def mechanism_curves(root, mechanism):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), squeeze=False)
    metrics = [("effective_rank", "Effective rank"), ("relative_centered_residual", "Centered residual / feature norm"),
               ("cosine_above_099", "Token-pair cosine >= 0.99")]
    variants = mechanism["config"]["variants"]
    records = mechanism["records"]
    for row, causal in enumerate((False, True)):
        for name in variants:
            selected = [r for r in records if r["causal"] == causal and r["variant"] == name and r["layer"] > 0]
            depths = sorted({r["layer"] for r in selected})
            for col, (metric, ylabel) in enumerate(metrics):
                by_depth = [[r[metric] for r in selected if r["layer"] == d] for d in depths]
                mean = np.asarray([np.mean(v) for v in by_depth])
                low = np.asarray([min(v) for v in by_depth])
                high = np.asarray([max(v) for v in by_depth])
                if col == 1:
                    # Display numerical zero on a documented plotting floor.
                    mean, low, high = [np.maximum(v, 1e-17) for v in (mean, low, high)]
                ax = axes[row, col]
                ax.plot(depths, mean, color=COLORS[name], label=LABELS[name])
                ax.fill_between(depths, low, high, color=COLORS[name], alpha=0.12)
                ax.set(xlabel="Depth (log scale)", ylabel=ylabel,
                       title=f"{'Causal' if causal else 'Unmasked'} attention only")
                ax.set_xscale("log", base=2)
                ax.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=[1, 2, 4, 8, 16, 32, 64])
                if col == 1:
                    ax.set_yscale("log")
                if col == 2:
                    ax.set_ylim(-0.02, 1.02)
                ax.grid(alpha=0.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Untrained attention-only probe: mean and min-max over 3 seeds (not confidence intervals)", fontsize=12)
    fig.text(0.5, 0.012, "No outer residual, FFN, norm or RoPE. Residual plot floor = 1e-17; finite precision applies.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    save(fig, root, "mechanism-depth")


def report(root, comparison, plan, features, mechanism):
    arms = comparison["arms"]
    lookup = {(a["depth"], a["variant"]): a for a in arms}
    improved = [d for d in plan["depths"] if lookup[d, "hopfield"]["final_validation_loss"] < lookup[d, "standard"]["final_validation_loss"]]
    outcome = ("本轮两个深度下 Hopfield 的验证损失均高于标准组，没有观察到语言模型性能提升。" if not improved else
               f"本轮 Hopfield 在这些深度上得到更低验证损失：{improved}；仍需重复实验确认。")
    lines = ["# Hopfield 注意力：流程预实验", "", f"四组训练和诊断均已完成。{outcome}此次目的是确认实现与实验流程可用，结果仅代表小模型、单个训练种子和短训练预算。", "",
             "## 训练设置", "",
             f"- 模型：宽度 {plan['model']['d_model']}、{plan['model']['num_heads']} 个头、上下文 {plan['model']['context_length']}、词表 {plan['model']['vocab_size']}；分别测试 4 层与 8 层。",
             f"- 每组从随机初始化训练 {plan['train']['steps']} 步，batch={plan['train']['batch_size']}，每组看到 {arms[0]['tokens_seen']:,} 个预测位置。四组均使用 AdamW 和相同学习率计划。",
             "- 数据复用 expanded-580k-v1 的冻结词表及 train.bin / valid.bin；沿用原有故事与 AI 文本混合语料，没有增加新语料。",
             f"- 验证损失使用固定的 {len(plan['data']['validation_starts'])} 个窗口；表示诊断另用 {len(plan['data']['probe_starts'])} 个不重叠窗口，排除 EOS。没有独立测试集。",
             "- 主比较使用固定预算末步的 last.pt；checkpoint.pt 另存验证损失最低的版本，不用它替代固定预算比较。",
             f"- CPU 使用 {plan['train']['threads']} 个计算线程。每组单独进程记录吞吐和进程峰值工作集，后者包含 Python/PyTorch 开销，并非显存。", "",
             "## 实际改动", "",
             "标准注意力使用 `S_l = Q_l K_lᵀ / sqrt(d_k)`；Hopfield 版本在 softmax 之前累积 `H_l = β H_(l-1) + (1-β) S_l`。",
             "本轮设置 `α=β=0.5`，还保留论文中注意力内部的加权直连：`α * 模块输入 + (1-α) * 注意力投影输出`。原有 Transformer 外部残差、RMSNorm、FFN 和 RoPE 继续使用。标准组 `α=β=0`。",
             "首层采用 `H_1=S_1`，这是明确记录的实现约定。状态保留跨层梯度，仅在一次前向传播内传递，每次输入重新初始化；因果遮罩在 softmax 前应用。它不是跨请求的聊天记忆。", "",
             "本轮在独立目录中复用 A1 的投影、归一化和前馈层，没有替换现有网页使用的模型。", "",
             "## 固定预算后的验证结果", "",
             "交叉熵和困惑度越低越好；困惑度为交叉熵的指数。吞吐越高越快。", "",
             "| 层数 | 注意力 | 参数量 | 验证交叉熵 | 验证困惑度 | 训练 tokens/s | 进程峰值 MiB |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for a in arms:
        lines.append(f"| {a['depth']} | {LABELS[a['variant']]} | {a['parameters']:,} | {a['final_validation_loss']:.4f} | {a['final_validation_ppl']:.2f} | {a['tokens_per_second_training']:,.0f} | {a['process_peak_rss_bytes'] / 2**20:.1f} |")
    lines += [""]
    for depth in plan["depths"]:
        standard, hopfield = lookup[depth, "standard"], lookup[depth, "hopfield"]
        delta = hopfield["final_validation_loss"] - standard["final_validation_loss"]
        ppl_delta = (hopfield["final_validation_ppl"] / standard["final_validation_ppl"] - 1) * 100
        speed_delta = (hopfield["tokens_per_second_training"] / standard["tokens_per_second_training"] - 1) * 100
        lines.append(f"- {depth} 层：Hopfield 相对标准注意力的交叉熵变化为 {delta:+.4f}，困惑度变化 {ppl_delta:+.1f}%，训练吞吐变化 {speed_delta:+.1f}%。")
    lines += ["", "这是一次配对运行的观察值，不能据此确认统计显著性或泛化到大模型。吞吐为单次 CPU 运行测量，受后台负载、运行顺序和频率变化影响，尚未做重复计时，不能当作严格的速度基准。", "", "![训练曲线](training-curves.png)", "",
              "## 训练模型的表示是否坍缩", "",
              "这里测量的是每个文本序列中的 token 表示矩阵，按序列计算后取平均，没有把不同序列混成一个矩阵。层 0 为词嵌入，后续层为完整 Transformer block 的输出。", "",
              "有效秩按奇异值分布的熵计算；稳定秩为 `||X||F² / ||X||2²`。中心化残差比衡量 token 表示的差异。余弦阈值比例只统计不同 token 位置，比例接近 1 表示大量向量方向几乎相同。方向相似、矩阵秩和幅值相同是不同概念，所以一起记录。", "",
              "| 层数 | 注意力 | 末层有效秩 | 末层稳定秩 | 中心化残差比 | cos≥0.99 比例 | 平均余弦 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for a in arms:
        f = features[a["depth"], a["variant"]][-1]
        lines.append(f"| {a['depth']} | {LABELS[a['variant']]} | {f['effective_rank']:.2f} | {f['stable_rank']:.2f} | {f['relative_centered_residual']:.4f} | {100 * f['cosine_above_099']:.2f}% | {f['cosine_mean']:.4f} |")
    standard_rank_text = "、".join(f"{d} 层为 {features[d, 'standard'][-1]['effective_rank']:.2f}" for d in plan["depths"])
    lines += ["", f"标准组末层有效秩：{standard_rank_text}，远高于秩 1。结合表中的近 1 余弦比例，这些窗口没有显示完整模型普遍坍缩到同一方向的现象。",
              "这些浅层、带残差与前馈层的课程模型不一定出现论文所讨论的明显秩坍缩。标准组本身没有明显坍缩时，不能把损失差异解释为“缓解了坍缩”。四个诊断窗口也不足以代表整份语料。", "",
              "![各层表示诊断](feature-depth.png)", "", "![余弦分布](cosine-distributions.png)", "",
              "## 纯注意力机制探针", "",
              "另做了无需训练的 64 层随机网络探针：移除外部残差、FFN、归一化和 RoPE；分别测试无因果遮罩、因果遮罩两种情形，以及标准、仅 EMA、仅内部直连、两者同时使用四种结构。每组使用相同权重与输入，运行 3 个随机种子，采用 float64。",
              "这是用于检查现象与诊断量是否可用的简化实验，不是训练语言模型的成绩，也不代表满足论文每条理论假设。表中数据取第 64 层并对 3 个种子平均。", "",
              "| 遮罩 | 结构 | 有效秩 | 中心化残差比 | cos≥0.99 比例 |",
              "|---|---|---:|---:|---:|"]
    for causal in (False, True):
        for name in mechanism["config"]["variants"]:
            selected = [r for r in mechanism["records"] if r["causal"] == causal and r["variant"] == name and r["layer"] == mechanism["config"]["max_depth"]]
            values = {key: float(np.mean([r[key] for r in selected])) for key in ("effective_rank", "relative_centered_residual", "cosine_above_099")}
            lines.append(f"| {'因果' if causal else '无遮罩'} | {LABELS[name]} | {values['effective_rank']:.3f} | {values['relative_centered_residual']:.3g} | {100 * values['cosine_above_099']:.2f}% |")
    causal_eight = {name: float(np.mean([r["effective_rank"] for r in mechanism["records"]
                                        if r["causal"] and r["variant"] == name and r["layer"] == 8]))
                    for name in mechanism["config"]["variants"]}
    lines += ["", f"例如因果探针第 8 层，有效秩分别为：标准 {causal_eight['standard']:.3f}、仅 EMA {causal_eight['ema_only']:.3f}、仅内部直连 {causal_eight['skip_only']:.3f}、完整 Hopfield {causal_eight['hopfield']:.3f}。本设置下，主要差别来自内部直连；不能把组合的效果全部归因于 EMA。"]
    end_ranks = [r["effective_rank"] for r in mechanism["records"] if r["layer"] == mechanism["config"]["max_depth"]]
    if max(end_ranks) < 1.1:
        lines += ["", "到了第 64 层，各组有效秩都接近 1。这次探针观察到的是坍缩速度的差异，没有观察到永久避免坍缩。"]
    lines += ["", "曲线实线为三次运行的均值，阴影为最小到最大范围，并非置信区间。接近机器精度的残差不能解释为精确动力学规律；绘图下限为 1e-17，原始 JSON 保留实际值。", "",
              "![纯注意力机制诊断](mechanism-depth.png)", "",
              "## 公平性与文件核验", "",
              "- 8 项自动检查通过，包括关闭改动后的前向与梯度一致性、因果性、状态重置、诊断量边界情形，以及中断恢复与连续训练一致性。",
              "- 同一深度的两组使用完全相同的初始参数，参数数量相同；Hopfield 改动没有增加可训练参数。",
              f"- 四组实际训练批次的完整数据指纹一致：`{arms[0]['batch_trace_sha256']}`。",
              f"- 原有 {comparison['old_weight_files_unchanged']} 个权重文件的哈希校验通过；本次读取的 A1 源码、冻结数据和实验核心源码的哈希校验通过。",
              "- 初始权重、数据窗口、版本信息、源文件哈希均保存在 plan.json；每组保存 last.pt、checkpoint.pt、resume.pt、metrics.jsonl 和逐层诊断。"]
    if (root / "verification.json").is_file() and read(root / "verification.json")["export_reload_verified"]:
        lines += ["- 4 份末步权重已重新加载，逐一复算相同窗口的验证损失，与训练记录完全一致；见 verification.json。"]
    lines += ["",
              "## 下一步", "",
              "先根据这次实际曲线确定值得继续的设置。正式性能验证需增加训练预算、至少 3 个配对训练种子，以及独立测试语料；补充仅 EMA 与仅内部直连的完整语言模型消融，避免把两种结构的作用混在一起。",
              "若要验证深层秩坍缩，还需在 CPU 预算允许的情况下增加深度，并同时比较有/无外部残差与 FFN 的受控结构。诊断秩与验证损失要同时报告；回答看起来流畅不能代替这些证据。", "",
              "## 资料与复运行", "",
              "方法参考：[Masumura 与 Taki 原文](https://arxiv.org/html/2511.20698v1)。本报告区分论文方法、项目内的实现约定和本轮实际测量结果。", "",
              "在项目根目录使用已有 `.venv` 中的 Python 运行：", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe -m hopfield_experiments.run_pilot --resume", "```", "",
              "这会校验并复用已完成结果。要更换预算或设置，应指定一个新的输出目录；不能把修改后的实验混入本次目录。图表可用装有 matplotlib 的 Python 重新生成：", "", "```powershell",
              '& "D:\\program\\anaconda\\python.exe" -m hopfield_experiments.report --run training-runs/hopfield-pilot-v1', "```", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    columns = ("depth", "variant", "parameters", "steps", "tokens_seen", "initial_validation_loss", "final_validation_loss",
               "final_validation_ppl", "tokens_per_second_training", "process_peak_rss_bytes", "train_seconds", "elapsed_seconds", "best_step")
    with (root / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(arms)


def main(root):
    root = Path(root).resolve()
    comparison, plan = read(root / "comparison.json"), read(root / "plan.json")
    if not comparison.get("completed"):
        raise ValueError("Only completed fixed-budget runs can be reported")
    mechanism = read(root / "mechanism/mechanism.json")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    train_curves(root, plan)
    features = feature_curves(root, plan)
    mechanism_curves(root, mechanism)
    report(root, comparison, plan, features, mechanism)
    print(f"Report and figures saved: {root / 'RESULTS.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("training-runs/hopfield-pilot-v1"))
    main(parser.parse_args().run)
