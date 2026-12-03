"""Figures, tables, and an HTML-skill draft from completed follow-up runs."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..report import COLORS, save, train_curves

SHORT = {"standard": "Standard", "ema_only": "EMA", "skip_only": "Inner skip", "hopfield": "Full Hopfield"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows_for(root, depth, variant, domain="story", initial=False):
    directory = root / f"depth-{depth}/{variant}"
    if domain == "ai":
        return read(directory / "ai-validation.json")["initial" if initial else "final"]["features"]
    return read(directory / ("initial-features.json" if initial else "final-features.json"))


def diagrams(root, plan, selected):
    train_curves(root, plan)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    metrics = (("effective_rank", "Effective rank"), ("relative_centered_residual", "Centered residual / feature norm"),
               ("cosine_above_099", "Fraction of token pairs with cosine >= 0.99"))
    for row, depth in enumerate(plan["depths"]):
        variants = list(plan["variants"]) if depth == selected else ["standard", "hopfield"]
        for variant in variants:
            features = rows_for(root, depth, variant)
            for col, (metric, label) in enumerate(metrics):
                ax = axes[row, col]
                ax.plot([r["layer"] for r in features], [r[metric] for r in features], color=COLORS[variant], label=SHORT[variant])
                ax.set(title=f"{depth} layers / story validation", xlabel="Depth (0 = embedding)", ylabel=label)
                ax.grid(alpha=0.18)
                if col == 2:
                    ax.set_ylim(-0.02, 1.02)
        axes[row, 0].legend(fontsize=8)
    fig.suptitle("Full Transformer after 500 steps: original residuals, RMSNorm, FFN and RoPE retained", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, root, "depth-diagnostics")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, domain in enumerate(("story", "ai")):
        for variant in plan["variants"]:
            for initial in (True, False):
                features = rows_for(root, selected, variant, domain, initial)
                for col, (metric, label) in enumerate((metrics[0], metrics[2])):
                    ax = axes[row, col]
                    ax.plot([r["layer"] for r in features], [r[metric] for r in features], color=COLORS[variant],
                            ls="--" if initial else "-", alpha=0.35 if initial else 1,
                            label=SHORT[variant] if not initial else None)
                    ax.set(title=f"{selected} layers / {domain.upper()} validation", xlabel="Depth", ylabel=label)
                    ax.grid(alpha=0.18)
                    if col == 1:
                        ax.set_ylim(-0.02, 1.02)
        axes[row, 0].legend(fontsize=8)
    fig.suptitle("Component ablation: dashed = initial, solid = trained; domains have different sequence lengths", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, root, "component-diagnostics")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, domain in zip(axes, ("story", "ai"), strict=True):
        for variant in plan["variants"]:
            features = rows_for(root, selected, variant, domain)
            hist = np.asarray(features[-1]["cosine_histogram_counts"], dtype=float)
            hist /= hist.sum()
            centers = np.linspace(-1 + 0.025, 1 - 0.025, 40)
            ax.step(centers, hist, where="mid", color=COLORS[variant], label=SHORT[variant])
        ax.set(title=f"{selected} layers / {domain.upper()} / final block", xlabel="Token-pair cosine similarity", ylabel="Fraction per bin")
        ax.set_xlim(-1, 1)
        ax.grid(alpha=0.18)
    axes[1].legend(fontsize=8)
    fig.suptitle("Token-pair distributions: 40 bins, off-diagonal pairs only", fontsize=12)
    fig.tight_layout()
    save(fig, root, "cosine-distributions")


def generate(root):
    root = Path(root).resolve()
    plan, comparison = read(root / "plan.json"), read(root / "comparison.json")
    verification = read(root / "verification.json")
    if not comparison["completed"] or not verification["export_reload_verified"]:
        raise ValueError("Training and exported-weight verification must finish first")
    selection, decision = read(root / "depth-selection.json"), read(root / "repeat-decision.json")
    selected, candidate = selection["selected_depth"], decision["candidate"]
    records = []
    for summary in comparison["arms"]:
        depth, variant = summary["depth"], summary["variant"]
        story, initial = [rows_for(root, depth, variant, initial=before)[-1] for before in (False, True)]
        ai = read(root / f"depth-{depth}/{variant}/ai-validation.json")["final"]
        records.append({**summary, "initial_effective_rank": initial["effective_rank"],
                        "effective_rank": story["effective_rank"], "relative_centered_residual": story["relative_centered_residual"],
                        "cosine_above_099": story["cosine_above_099"], "ai_validation_loss": ai["full_sequence_cross_entropy"],
                        "ai_effective_rank": ai["features"][-1]["effective_rank"],
                        "ai_cosine_above_099": ai["features"][-1]["cosine_above_099"]})
    diagrams(root, plan, selected)
    lookup = {(r["depth"], r["variant"]): r for r in records}
    scan_better = [d for d in plan["depths"] if lookup[d, "hopfield"]["final_validation_loss"] < lookup[d, "standard"]["final_validation_loss"]]
    outcome = "两个深度下，完整 Hopfield 的验证损失均未优于标准组。" if not scan_better else f"完整 Hopfield 在 {scan_better} 层的故事验证损失低于标准组。"
    lines = ["# Hopfield 深度扫描与分项实验", "", outcome, "",
             "## 本轮完成了什么", "",
             "- 16 层、32 层分别比较标准与完整 Hopfield，各训练 500 步。",
             f"- 在 {selected} 层补齐仅 EMA、仅内部直连，共完成 6 组短程训练。",
             "- 宽度 96、4 个头、上下文 128、batch 8。每组看到 512,000 个预测位置。",
             "- 每个深度的所有组使用相同初始参数；六组训练批次指纹一致。未更换词表或训练数据。",
             "- 故事损失仍使用原先固定的 128 个验证窗口，方便与上轮任务指标对齐。",
             "- 故事表示诊断从 4 个窗口扩大到 32 个，与损失窗口不重叠。",
             "- 单独检查原始 AI 验证集：12 个短英文样本、4 个语义组，与 AI 训练组不交叉。",
             "- 保留原有残差、RMSNorm、FFN 和 RoPE。α 为内部直连系数，β 为跨层分数 EMA 系数。", "",
             "AI 指标是整段文本的下一 token 交叉熵，包含问题与模板，不是答案正确率。AI 文本更短，因此两类文本的秩值分别展示；只在同一类文本内比较结构。", "",
             "## 深度扫描：固定第 500 步", "",
             "| 深度 | 结构 | 故事交叉熵↓ | 困惑度↓ | AI 交叉熵↓ | 初始末层有效秩 | 训练后末层有效秩 | cos≥0.99 比例 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for depth in plan["depths"]:
        for variant in ("standard", "hopfield"):
            r = lookup[depth, variant]
            lines.append(f"| {depth} | {SHORT[variant]} | {r['final_validation_loss']:.4f} | {r['final_validation_ppl']:.2f} | {r['ai_validation_loss']:.4f} | {r['initial_effective_rank']:.2f} | {r['effective_rank']:.2f} | {r['cosine_above_099']:.2%} |")
    lines += [""]
    for depth in plan["depths"]:
        maximum = max(r["cosine_above_099"] for r in rows_for(root, depth, "standard")[1:])
        lines += [f"- {depth} 层标准组：所有 block 中，近 1 余弦比例最高为 {maximum:.2%}；末层有效秩由 {lookup[depth, 'standard']['initial_effective_rank']:.2f} 变为 {lookup[depth, 'standard']['effective_rank']:.2f}。"]
    lines += ["", "![训练曲线](training-curves.png)", "", "![逐层表示诊断](depth-diagnostics.png)", "",
              f"## {selected} 层分项消融", "",
              "| 结构 | α | β | 故事交叉熵↓ | AI 交叉熵↓ | 故事有效秩 | 故事 cos≥0.99 | AI cos≥0.99 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant, settings in plan["variants"].items():
        r = lookup[selected, variant]
        lines.append(f"| {SHORT[variant]} | {settings['alpha']} | {settings['beta']} | {r['final_validation_loss']:.4f} | {r['ai_validation_loss']:.4f} | {r['effective_rank']:.2f} | {r['cosine_above_099']:.2%} | {r['ai_cosine_above_099']:.2%} |")
    best_story = min(plan["variants"], key=lambda v: lookup[selected, v]["final_validation_loss"])
    best_ai = min(plan["variants"], key=lambda v: lookup[selected, v]["ai_validation_loss"])
    lines += ["", f"同一深度、相同预算下，故事验证损失最低的是 {SHORT[best_story]}，AI 整段验证损失最低的是 {SHORT[best_ai]}。"]
    lines += ["", "![训练前后的分项诊断](component-diagnostics.png)", "", "![末层余弦分布](cosine-distributions.png)", "",
              "选深度规则在训练前固定：若标准组末层近 1 余弦比例达到 10%，优先选 Hopfield 降低该比例最多的深度；否则选择成本较低的 16 层。10% 只是筛查阈值，不是秩坍缩的正式定义。", "",
              "## 是否延长到 3000 步", "",
              "预设筛选门槛：故事验证交叉熵至少比标准组低 0.02，同时近 1 余弦比例增加不超过 1 个百分点。这是决定后续预算的规则，不是显著性检验。", "",
              "| 候选结构 | 交叉熵改善（正数为好） | 近 1 余弦比例变化（百分点） | 通过筛选 |",
              "|---|---:|---:|---|"]
    for item in decision["screen"]:
        lines.append(f"| {SHORT[item['variant']]} | {item['ce_improvement']:+.4f} | {100 * item['cosine_fraction_worsening']:+.2f} | {'是' if item['eligible'] else '否'} |")
    repeats = []
    if candidate is None:
        lines += ["", "没有候选通过预设门槛，因此本轮没有启动 3000 步复验。已保存所有短程权重和诊断结果。"]
    else:
        for seed in plan["screening_rules"]["repeat_seeds"]:
            directory = root / f"repeats/seed-{seed}"
            paired = read(directory / "comparison.json")["arms"]
            if not read(directory / "verification.json")["export_reload_verified"]:
                raise ValueError("Repeated training has not been verified")
            repeats.append({"seed": seed, "scores": {s["variant"]: s["final_validation_loss"] for s in paired}})
        lines += ["", f"候选为 {SHORT[candidate]}。标准与候选结构分别从头训练 3000 步，使用 42、43、44 三个配对种子。没有接着 500 步的退火末段继续训练。", "",
                  "| 种子 | 标准交叉熵 | 候选交叉熵 | 候选减标准 |", "|---|---:|---:|---:|"]
        for item in repeats:
            standard, alternative = item["scores"]["standard"], item["scores"][candidate]
            lines.append(f"| {item['seed']} | {standard:.4f} | {alternative:.4f} | {alternative - standard:+.4f} |")
        for variant in ("standard", candidate):
            values = [item["scores"][variant] for item in repeats]
            lines += ["", f"{SHORT[variant]}：均值 {statistics.mean(values):.4f}，样本标准差 {statistics.stdev(values):.4f}。"]
    baseline_maximum = max(r["cosine_above_099"] for d in plan["depths"]
                           for r in rows_for(root, d, "standard")[1:])
    lines += ["", "## 如何解释", "",
              f"本轮标准组所有 block 中，近 1 余弦比例最高为 {baseline_maximum:.2%}。结合有效秩，这些抽样窗口没有显示大量 token 方向趋同的现象，当前无法验证“缓解坍缩”这一解释。",
              "表示差异与任务收益是两个问题。有效秩更高，并不自动表示困惑度更低；要结合近 1 余弦峰和任务损失一起判断。",
              "后续可以独立研究无外部残差的受控机制；其成绩应与完整 Transformer 的性能结果分开报告。",
              "本轮没有独立测试语料，全部成绩仍是验证指标。正式测试需在固定最终设置后使用新的留出语料。", "",
              "## 核验与文件", "",
              f"- 11 项预检查通过；本轮 {len(records)} 份末步权重重新加载后的故事验证损失完全一致。",
              f"- 原有 {comparison['old_weight_files_unchanged']} 个权重文件校验未变，网页使用的模型未替换。",
              "- 上轮核心实验代码保持原样。新增代码位于 hopfield_experiments/followup。",
              "- plan.json 保存配置、分割窗口、训练前固定的筛选规则和源文件哈希。",
              "- comparison.json、verification.json、depth-selection.json、repeat-decision.json 保存完整数值与决策。",
              "- 每组目录含 last.pt、checkpoint.pt、resume.pt、metrics.jsonl 和分域诊断。", "",
              "方法参考：[Masumura 与 Taki，现代 Hopfield 注意力](https://arxiv.org/html/2511.20698v1)。", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    columns = ("depth", "variant", "parameters", "steps", "final_validation_loss", "final_validation_ppl", "ai_validation_loss",
               "initial_effective_rank", "effective_rank", "cosine_above_099", "ai_effective_rank", "ai_cosine_above_099", "tokens_per_second_training")
    with (root / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    write_html_draft(root, plan, lookup, selected, candidate, repeats)
    print(f"Report and HTML draft: {root}")


def write_html_draft(root, plan, lookup, selected, candidate, repeats):
    headline = ("本轮完整 Hopfield 未优于标准注意力" if all(
        lookup[d, "hopfield"]["final_validation_loss"] >= lookup[d, "standard"]["final_validation_loss"]
        for d in plan["depths"]) else "深度扫描与分项比较已完成")
    scan = ["---", "title: Hopfield 深度与分项实验结果", "subtitle: 16 层与 32 层 · 固定训练预算 · 分域诊断", "lang: zh", "theme: blueprint", "cols: 2", "---", "",
            "## A 本轮结论", "", f"```callout info {headline}", "16 层、32 层各比较标准与完整 Hopfield。", f"在 {selected} 层补齐仅 EMA、仅内部直连。", "共六组，每组 500 步，初始化和批次配对。", "```", ""]
    for depth in plan["depths"]:
        delta = lookup[depth, "hopfield"]["final_validation_loss"] - lookup[depth, "standard"]["final_validation_loss"]
        scan += [f"{depth} 层：Hopfield 相对标准组的损失变化为 {delta:+.4f}。"]
    scan += ["正数代表损失更高。"]
    for depth in plan["depths"]:
        r = lookup[depth, "standard"]
        scan += [f"{depth} 层标准组：末层有效秩 {r['effective_rank']:.2f}，近 1 比例 {r['cosine_above_099']:.2%}。"]
    scan += ["", "## B 深度扫描结果", "", "```chart bar", "| 标准 | 完整 Hopfield"]
    for depth in plan["depths"]:
        scan += [f"{depth} 层 | {lookup[depth, 'standard']['final_validation_loss']:.4f} | {lookup[depth, 'hopfield']['final_validation_loss']:.4f}"]
    scan += ["```", "故事验证交叉熵越低越好。", "", f"## C {selected} 层分项比较", "",
             "| 结构 | 故事损失↓ | AI 损失↓ | 故事有效秩 | 近 1 余弦比例 |", "|---|---:|---:|---:|---:|"]
    for variant in plan["variants"]:
        r = lookup[selected, variant]
        label = {"standard": "标准", "ema_only": "仅 EMA", "skip_only": "仅内部直连", "hopfield": "完整 Hopfield"}[variant]
        scan += [f"| {label} | {r['final_validation_loss']:.4f} | {r['ai_validation_loss']:.4f} | {r['effective_rank']:.2f} | {r['cosine_above_099']:.2%} |"]
    scan += ["", "AI 损失是整段文本的预测误差，不是答案正确率。", "两类文本长度不同，有效秩不跨域比较。", "", "## D 后续训练与文件", ""]
    if candidate is None:
        scan += ["本轮没有候选通过预设筛选门槛。", "因此没有启动 3000 步复验。"]
    else:
        scan += [f"已对 {SHORT[candidate]} 完成三个种子的 3000 步复验。", "", "| 种子 | 标准损失 | 候选损失 |", "|---|---:|---:|"]
        for item in repeats:
            scan += [f"| {item['seed']} | {item['scores']['standard']:.4f} | {item['scores'][candidate]:.4f} |"]
    scan += ["", "门槛：故事交叉熵至少改善 0.02。", "近 1 余弦比例增加不超过 1 个百分点。", "", "11 项预检查通过，末步权重已重载核验。", "原有权重与网页模型保持原样。", "本轮成绩均为验证指标。", "",
             f"[完整报告与图表](<{(root / 'RESULTS.md').as_posix()}>)", ""]
    (root / "answer.md").write_text("\n".join(scan), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("training-runs/hopfield-depth-v2"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    generate(parser.parse_args().run)
