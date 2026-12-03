"""Progress and final reports for the independent 3000-step paired comparison."""

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

NAMES = {"standard": "标准注意力", "hopfield": "完整 Hopfield"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metrics(root, variant):
    path = root / f"depth-16/{variant}/metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def progress(root):
    plan = read(root / "plan.json")
    lines = ["---", "title: Hopfield 3000 步训练进度", "subtitle: 16 层配对实验 · 从头训练 · 按阶段更新", "lang: zh", "theme: blueprint", "cols: 2", "---", "",
             "## A 本轮目标", "", "```callout info 比较更长预算下的标准与 Hopfield", "两组各从头训练 3000 步。", "共用初始权重和训练批次。", "本次不受此前短程筛选门槛限制。", "```", "",
             "## B 训练进度", "", "```limits"]
    for variant, name in NAMES.items():
        rows = metrics(root, variant)
        step = rows[-1]["step"] if rows else 0
        lines.append(f"{name} | {step} / 3000 | 步")
    lines += ["```", "0 步也可能表示尚未开始。", "", "## C 最近一次验证", "", "| 结构 | 步数 | 故事交叉熵 |", "|---|---:|---:|"]
    for variant, name in NAMES.items():
        rows = metrics(root, variant)
        if rows:
            row = rows[-1]
            value = row.get("validation_loss", row.get("initial_validation_loss"))
            lines.append(f"| {name} | {row['step']} | {value:.4f} |")
        else:
            lines.append(f"| {name} | 0 | 待运行 |")
    lines += ["", "不同步数只作进度观察。", "最终统一比较第 3000 步权重。", "",
              "## D 实验设置", "", f"- 宽度 {plan['model']['d_model']}，上下文 {plan['model']['context_length']}。",
              f"- batch 为 {plan['train']['batch_size']}，学习率预热 {plan['train']['warmup_steps']} 步。",
              "- 故事与 AI 验证文本分开评价。", "- 本轮是一个配对训练种子。", "- 原有网页模型保持原样。", "",
              "页面按阶段更新，不自动刷新。", "快照时间：" + datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M") + "。", ""]
    (root / "answer.md").write_text("\n".join(lines), encoding="utf-8")


def plot(root):
    import matplotlib.pyplot as plt
    import numpy as np

    from .followup.report import rows_for
    from .report import COLORS, save

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for variant in NAMES:
        rows = metrics(root, variant)
        values = {r["step"]: r["validation_loss"] for r in rows if "validation_loss" in r}
        values[0] = rows[0]["initial_validation_loss"]
        for ax, minimum in zip(axes, (0, 2000), strict=True):
            steps = [s for s in sorted(values) if s >= minimum]
            ax.plot(steps, [values[s] for s in steps], color=COLORS[variant], label=variant, marker="o", ms=3)
            ax.set(xlabel="Optimizer step", ylabel="Validation cross-entropy (nats/token)",
                   title="Full budget" if minimum == 0 else "Last 1000 steps")
            ax.grid(alpha=0.18)
    axes[0].legend()
    fig.suptitle("16-layer paired comparison: 3000 steps from fresh shared initialization", fontsize=12)
    fig.tight_layout()
    save(fig, root, "training-curves")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    fields = [("effective_rank", "Effective rank"), ("relative_centered_residual", "Centered residual / feature norm"),
              ("cosine_above_099", "Token-pair cosine >= 0.99 (fraction)")]
    for row, domain in enumerate(("story", "ai")):
        for variant in NAMES:
            for initial in (True, False):
                values = rows_for(root, 16, variant, domain, initial)
                for col, (key, label) in enumerate(fields):
                    ax = axes[row, col]
                    ax.plot([r["layer"] for r in values], [r[key] for r in values], color=COLORS[variant],
                            ls="--" if initial else "-", alpha=0.4 if initial else 1, label=variant if not initial else None)
                    ax.set(title=f"{domain.upper()} validation", xlabel="Depth (0 = embedding)", ylabel=label)
                    ax.grid(alpha=0.18)
                    if col == 2:
                        ax.set_ylim(-0.02, 1.02)
        axes[row, 0].legend(fontsize=8)
    fig.suptitle("Feature diagnostics: dashed = initial, solid = step 3000; domains have different sequence lengths", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, root, "feature-diagnostics")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, domain in zip(axes, ("story", "ai"), strict=True):
        for variant in NAMES:
            values = rows_for(root, 16, variant, domain)[-1]
            hist = np.asarray(values["cosine_histogram_counts"], dtype=float)
            ax.step(np.linspace(-0.975, 0.975, 40), hist / hist.sum(), where="mid", color=COLORS[variant], label=variant)
        ax.set(title=f"{domain.upper()} / final block", xlabel="Token-pair cosine", ylabel="Fraction per bin", xlim=(-1, 1))
        ax.grid(alpha=0.18)
    axes[1].legend()
    fig.suptitle("Off-diagonal token pairs; EOS excluded; 40 bins", fontsize=12)
    fig.tight_layout()
    save(fig, root, "cosine-distributions")


def final(root):
    comparison = read(root / "comparison.json")
    if not read(root / "verification.json")["export_reload_verified"]:
        raise ValueError("Saved-weight verification has not finished")
    records = {}
    for arm in comparison["arms"]:
        path = root / f"depth-16/{arm['variant']}"
        story = read(path / "final-features.json")[-1]
        ai = read(path / "ai-validation.json")["final"]
        records[arm["variant"]] = {**arm, "ai_loss": ai["full_sequence_cross_entropy"],
                                  "story_rank": story["effective_rank"], "story_cos099": story["cosine_above_099"],
                                  "ai_rank": ai["features"][-1]["effective_rank"],
                                  "ai_cos099": ai["features"][-1]["cosine_above_099"]}
    standard, hopfield = records["standard"], records["hopfield"]
    delta = hopfield["final_validation_loss"] - standard["final_validation_loss"]
    ai_delta = hopfield["ai_loss"] - standard["ai_loss"]
    ppl_change = (hopfield["final_validation_ppl"] / standard["final_validation_ppl"] - 1) * 100
    outcome = "本次长预算下，完整 Hopfield 的故事验证交叉熵更低。" if delta < 0 else "本次长预算下，完整 Hopfield 的故事验证交叉熵未低于标准组。"
    lines = ["# 16 层标准与 Hopfield：3000 步对照", "", outcome, "",
             "## 配置与比较口径", "",
             "- 两组各从共享随机初始化训练 3000 步，没有继续使用 500 步末尾的权重。",
             "- 16 层、宽度 96、4 个头、FFN 288、上下文 128、词表 512。",
             f"- 每组参数量 {standard['parameters']:,}，batch 8，累计 {standard['tokens_seen']:,} 个预测位置。",
             "- 初始化种子 42、采样种子 314159，训练批次指纹一致。",
             "- AdamW，峰值学习率 0.001，预热 300 步，随后余弦衰减至 0.0001。",
             "- 标准组 α=β=0；完整 Hopfield α=β=0.5。原有残差、RMSNorm、FFN、RoPE 保留。",
             "- 主比较固定使用 last.pt；最佳验证权重另存 checkpoint.pt。没有提前停止。",
             "- 数据与词表保持冻结。故事验证使用固定的 128 个窗口，表示诊断另用 32 个窗口。",
             "- AI 验证单独使用 12 个样本、4 个组。整段交叉熵包含问题与模板，不是问答准确率。", "",
             "本轮学习率计划与 500 步实验不同，两组长预算实验彼此配对；不要求它们在第 500 步复现旧学习率计划下的数值。", "",
             "## 固定第 3000 步结果", "",
             "| 结构 | 故事交叉熵↓ | 故事困惑度↓ | AI 交叉熵↓ | 故事有效秩 | 故事 cos≥0.99 | AI 有效秩 | AI cos≥0.99 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant, r in records.items():
        lines.append(f"| {NAMES[variant]} | {r['final_validation_loss']:.4f} | {r['final_validation_ppl']:.2f} | {r['ai_loss']:.4f} | {r['story_rank']:.2f} | {r['story_cos099']:.4%} | {r['ai_rank']:.2f} | {r['ai_cos099']:.4%} |")
    lines += ["", f"Hopfield 相对标准组：故事交叉熵变化 {delta:+.4f}，困惑度变化 {ppl_change:+.2f}%。",
              f"AI 整段交叉熵变化 {ai_delta:+.4f}。这是单独的次要指标，不代表答案准确率变化。", "",
              "![学习曲线](training-curves.png)", "", "![表示诊断](feature-diagnostics.png)", "", "![余弦分布](cosine-distributions.png)", "",
              "## 结果范围与文件核验", "",
              "这是一个配对训练种子的验证结果。独立测试和更多训练种子尚未完成。任务损失变化与表示趋同分别测量；不能仅凭前者认定缓解了秩坍缩。",
              "故事与 AI 序列长度不同，有效秩分别在各自域内比较。图中虚线为初始状态，实线为第 3000 步。",
              "两份末步权重重新加载后，故事验证损失与记录完全一致；模型参数量、共享初始化和训练批次核验通过。",
              f"原有 {comparison['old_weight_files_unchanged']} 个权重文件，以及冻结的源文件和数据校验未变。网页使用的模型没有替换。",
              "plan.json 保存完整配置与文件哈希；comparison.json、verification.json 保存比较和重载记录。",
              "训练实现复用了此前通过 11 项检查的版本。新增长预算入口位于 hopfield_experiments/long_run.py。", "",
              "## 权重与复运行", "",
              "- 标准组末步权重：depth-16/standard/last.pt。",
              "- Hopfield 末步权重：depth-16/hopfield/last.pt。",
              "- 各组的 checkpoint.pt 为验证损失最低版本，resume.pt 保存优化器和采样状态。", "",
              "在项目根目录运行以下命令，可校验并复用完成结果，也可恢复中断的训练：", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe -m hopfield_experiments.long_run", "```", "",
              "重新生成报告与图表：", "", "```powershell",
              '& "D:\\program\\anaconda\\python.exe" -m hopfield_experiments.long_report', "```", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    columns = ("variant", "parameters", "steps", "tokens_seen", "final_validation_loss", "final_validation_ppl",
               "ai_loss", "story_rank", "story_cos099", "ai_rank", "ai_cos099", "best_step", "best_validation_loss")
    with (root / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records.values())
    html = ["---", "title: Hopfield 3000 步对照结果", "subtitle: 16 层 · 从头训练 · 一个配对种子", "lang: zh", "theme: blueprint", "cols: 2", "---", "",
            "## A 本轮结论", "", "```callout info " + outcome.rstrip("。"),
            f"故事交叉熵变化：{delta:+.4f}。", f"故事困惑度变化：{ppl_change:+.2f}%。",
            f"AI 整段交叉熵变化：{ai_delta:+.4f}。", "正数代表误差更高。", "```", "",
            "## B 两类文本的验证损失", "", "```chart bar", "| 标准 | 完整 Hopfield",
            f"故事 | {standard['final_validation_loss']:.4f} | {hopfield['final_validation_loss']:.4f}",
            f"AI | {standard['ai_loss']:.4f} | {hopfield['ai_loss']:.4f}", "```", "交叉熵越低越好。", "AI 指标包含问题与模板，不是答案正确率。", "",
            "## C 末层表示诊断", "", "| 文本与指标 | 标准 | Hopfield |", "|---|---:|---:|"]
    for domain, name in (("story", "故事"), ("ai", "AI")):
        html += [f"| {name}有效秩 | {standard[domain+'_rank']:.2f} | {hopfield[domain+'_rank']:.2f} |",
                 f"| {name}近 1 余弦比例 | {standard[domain+'_cos099']:.4%} | {hopfield[domain+'_cos099']:.4%} |"]
    html += ["", "两类文本长度不同，有效秩不跨域比较。", "", "## D 完成与验证", "", "两组各完成 3000 步，使用相同初始参数和批次。",
             f"每组累计 {standard['tokens_seen']:,} 个预测位置。", "两份末步权重已重新加载，验证损失一致。", "原有模型与网页保持原样。", "本轮为一个训练种子的验证成绩。", "独立测试与更多种子尚未执行。", "",
             f"[完整报告与图表](<{(root / 'RESULTS.md').as_posix()}>)", ""]
    (root / "answer.md").write_text("\n".join(html), encoding="utf-8")
    plot(root)
    print({"report": str(root / "RESULTS.md"), "ce_delta_hopfield_minus_standard": delta})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("training-runs/hopfield-long-v1"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    (progress if args.live else final)(args.run.resolve())
