"""Evaluate fixed-budget and validation-selected RBF experiments after all arms finish."""

import argparse
import json
import re
from pathlib import Path

import torch

from . import WORKSPACE
from .data import evaluate_loss, load_examples
from .evaluate import repetition_fraction
from .inference import sample_answer
from .train import load_base, sha256, write_json


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def evaluate_run(run):
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    summaries = json.loads((run / "summaries.json").read_text(encoding="utf-8"))
    torch.set_num_threads(plan["threads"])
    corpus = Path(plan["corpus"]) / "exports"
    for split, expected in plan["data_sha256"].items():
        if sha256(corpus / f"{split}.jsonl") != expected:
            raise ValueError("Evaluation corpus changed")
    if sha256(Path(plan["base"])) != plan["base_sha256"] or sha256(Path(plan["teacher"])) != plan["teacher_sha256"]:
        raise ValueError("Base or teacher changed")
    base, tokenizer, model_config = load_base(Path(plan["base"]), Path(plan["tokenizer"]))
    splits = {split: load_examples(corpus / f"{split}.jsonl", tokenizer, model_config["context_length"])
              for split in ("train", "valid", "test")}
    train_prompts = {row["prompt"].strip().casefold() for row in splits["train"]}
    train_groups = {row["group_id"] for row in splits["train"]}
    if any(train_prompts & {row["prompt"].strip().casefold() for row in splits[split]}
           or train_groups & {row["group_id"] for row in splits[split]} for split in ("valid", "test")):
        raise ValueError("A held-out question/group appears in training")
    if any(row["prompt"].strip().casefold() in train_prompts for row in plan["probes"]):
        raise ValueError("Development probe appears in training")
    seen = splits["train"][::max(1, len(splits["train"]) // 8)][:8]
    rows = [*seen, *splits["valid"], *splits["test"], *plan["probes"]]
    del base
    model_files = []
    reference = Path(plan["reference_run"])
    for name, folder in (("historical-lora-teacher", "lora-r8"), ("historical-rbf", "genlora-r8")):
        directory = reference / folder
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        model_files.append((name, directory / "last-merged.pt", summary["final_checkpoint_sha256"]))
    for arm in plan["arms"]:
        name = arm["name"]
        summary = summaries[name]
        if summary["steps"] != plan["steps"]:
            raise ValueError("All arms must finish before reading final test answers")
        model_files.extend([
            (name + "/final", run / name / "last-merged.pt", summary["final_checkpoint_sha256"]),
            (name + "/validation-best", run / name / "checkpoint.pt", summary["selected_checkpoint_sha256"]),
        ])
    results, metrics = [], {}
    for name, path, expected_hash in model_files:
        if sha256(path) != expected_hash:
            raise ValueError("Evaluation checkpoint changed")
        model, _, config = load_base(path, Path(plan["tokenizer"]))
        if config != model_config:
            raise ValueError("Evaluation model architecture differs")
        generated = []
        for row in rows:
            sample = sample_answer(model, tokenizer, row["prompt"], max_new_tokens=64, temperature=0.0, seed=43)
            record = {"model": name, "id": row["id"], "split": row["split"], "prompt": row["prompt"],
                      "reference": row["response"], **sample, "temperature": 0.0, "seed": 43}
            generated.append(record)
            results.append(record)
        pad = tokenizer.byte_to_id[b"<|endoftext|>"]
        metrics[name] = {
            "checkpoint_sha256": expected_hash,
            "validation_answer_loss": evaluate_loss(model, splits["valid"], plan["micro_batch_size"], pad),
            "test_answer_loss": evaluate_loss(model, splits["test"], plan["micro_batch_size"], pad),
            "greedy_examples": len(generated),
            "greedy_empty_outputs": sum(not row["text"] for row in generated),
            "greedy_eos_outputs": sum(row["reason"] == "eos" for row in generated),
            "mean_repeated_word_trigram_fraction": sum(repetition_fraction(row["text"]) for row in generated) / len(generated),
            "exact_matches_by_split": {
                split: {"exact_matches": sum(normalized(row["text"]) == normalized(row["reference"])
                                              for row in generated if row["split"] == split),
                        "examples": sum(row["split"] == split for row in generated)}
                for split in ("train", "valid", "test", "new_development_probe")},
        }
        print(json.dumps({"evaluated": name, **metrics[name]}), flush=True)
        write_json(run / "generation-comparison.json", results)
        write_json(run / "evaluation.json", {
            "single_seed_pilot": True, "model_seed": plan["seed"], "generation_seed": 43,
            "checkpoint_selection": "validation_loss_and_predeclared_fixed_budget",
            "test_used_for_training_or_selection": False, "new_probes_fixed_before_training": True,
            "notes": "Loss, exact match, EOS, and repetition do not measure general semantic correctness.",
            "models": metrics})
        del model
    initialization = json.loads((run / "initialization-report.json").read_text(encoding="utf-8"))
    lines = [
        "# RBF：OLS 初始化与最速下降 CPU 对照", "",
        "本轮已实际训练并直接逐 token 生成。基础模型为手写 CS336 Transformer，578,400 参数、128 token 上下文、512 项冻结 BPE。",
        f"{len(splits['train'])} 条训练问答，{len(splits['valid'])} 条验证问答，{len(splits['test'])} 条测试问答；另有训练前固定的 {len(plan['probes'])} 条新观察题。",
        f"三个分支均训练 {plan['steps']} 次全量梯度更新；微批大小 {plan['micro_batch_size']} 只用于控制内存，梯度按全部答案 token 数加权累积。",
        "三组的 rank、适配层范围、可训练参数量和用于反向传播的答案 token 预算相同。所有原模型保持原样。", "",
        "## 实现", "",
        f"OLS 组固定原有随机隐向量，每个因子/分组从 {plan['candidates']} 个 [-3, 3] 候选高斯中心中，按多输出正交最小二乘的解释能量选择 {plan['adapter']['centers']} 个；SiLU 基函数始终保留。",
        f"随后在 float64 中用 SVD 最小二乘拟合已训练 LoRA 的 A/B 因子；rcond={plan['rcond']}，较小奇异值被截断，缓解病态系数。初始化没有读取验证或测试答案。",
        "后续问答训练更新隐向量与线性系数；选中的中心和高斯宽度固定。中心作为持久化缓冲区随适配器保存，合并权重仍可直接推理。",
        f"LoRA 更新矩阵的整体相对 Frobenius 拟合误差为 {initialization['relative_update_frobenius_error']:.4f}；这是矩阵误差，不是问答错误率。OLS 初始化用时 {initialization['elapsed_seconds']:.2f} 秒。",
        "最速下降组使用严格的负全量梯度方向和 Armijo 回溯：c=1e-4、缩步系数 0.5；无动量、梯度裁剪或自适应预条件。每次候选步都在全部训练答案上检查充分下降，拒绝时恢复原参数。",
        "AdamW 两组使用相同预热、余弦衰减、betas=(0.9, 0.95)、零权重衰减，均不裁剪梯度。", "",
        "## 可解释的比较范围", "",
        f"OLS 两组复用了先前训练 {plan['teacher_training_steps']} 步的 LoRA。原始初始化组没有这种知识迁移，因此它们之间的差异不能单独归因于最小二乘算法。教师训练成本没有计入本轮运行秒数。",
        "OLS+AdamW 与 OLS+最速下降从完全相同的模型张量出发，可用于观察这两种优化方案在相同反向传播预算下的表现。回溯搜索额外消耗训练集前向计算，另列次数，不宣称计算量完全相同。",
        "历史 LoRA/RBF 使用原来的小批训练预算，仅作为使用体验参考，不能据此作公平速度排名。单随机种子、少量问答不能支持论文级方法优劣结论。", "",
        "## 训练结果", "",
        "损失越低越好，但低损失不保证输出相关。best 按验证答案损失选择，final 按训练前固定的总更新次数保存；两者都展示。", "",
        "| 分支 | 可训练参数 | 初始训练损失 | 最终训练损失 | 初始验证损失 | 最低验证损失 / 步 | 最终验证损失 | 额外搜索前向轮数 | 本轮秒数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in plan["arms"]:
        name, value = arm["name"], summaries[arm["name"]]
        lines.append(f"| {name} | {value['trainable_parameters']:,} | {value['initial_training_answer_loss']:.4f} | "
                     f"{value['final_training_answer_loss']:.4f} | {value['initial_validation_answer_loss']:.4f} | "
                     f"{value['best_validation_answer_loss']:.4f} / {value['best_step']} | "
                     f"{value['final_validation_answer_loss']:.4f} | {value['line_search_forward_passes']} | {value['elapsed_seconds']:.1f} |")
    lines += ["", "## 生成与留出损失", "",
              "已有验证/测试问答虽未参与本轮训练，但在先前实验中已查看过；新增观察题用于检查新措辞，不等同于独立的大规模测试集。",
              "严格匹配忽略大小写与标点，会把正确的同义表达记为不匹配；不能当作语义正确率。", "",
              "| 版本 | 验证损失 | 测试损失 | 已见 8 题严格匹配 | 12 条新观察题严格匹配 | 空输出 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, metric in metrics.items():
        exact = metric["exact_matches_by_split"]
        lines.append(f"| {name} | {metric['validation_answer_loss']:.4f} | {metric['test_answer_loss']:.4f} | "
                     f"{exact['train']['exact_matches']}/{exact['train']['examples']} | "
                     f"{exact['new_development_probe']['exact_matches']}/{exact['new_development_probe']['examples']} | {metric['greedy_empty_outputs']} |")
    lines += ["", "## 全部直接生成输出", "",
              "所有输出使用相同提示模板 User/Assistant、temperature=0、最多新增 64 token；没有检索、答案替换或拒答门槛。"]

    def escaped(text):
        return (text or "（空输出）").replace("|", "\\|").replace("\n", " / ").replace("\r", "")

    for row in rows:
        label = "train_seen" if row["split"] == "train" else row["split"]
        lines += ["", f"### {row['id']} · {label} · {row['prompt']}", "",
                  "| 版本 | 原始输出 |", "| --- | --- |"]
        for name, _, _ in model_files:
            result = next(result for result in results if result["id"] == row["id"] and result["model"] == name)
            lines.append(f"| {name} | {escaped(result['text'])} |")
        lines += ["", f"参考答案：{row['response']}"]
    lines += ["", "## 算法来源", "",
              "- [Chen 等：多输出 RBF 正交最小二乘](https://www.southampton.ac.uk/~sqc/listP/c-icann1991.pdf)。本地将其选择准则用于适配器因子回归，属于新的教学实验用法。",
              "- [PyTorch 2.11：torch.linalg.lstsq](https://docs.pytorch.org/docs/2.11/generated/torch.linalg.lstsq.html)。",
              "- [Boyd / Vandenberghe：Convex Optimization，第 9 章](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)。回溯下降检查不构成 Transformer 非凸问题的全局收敛保证。", ""]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"evaluation_completed": str(run), "generated_records": len(results)}), flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORKSPACE / "fine-tuning-runs/rbf-ols-580k-v1")
    evaluate_run(parser.parse_args().run)
