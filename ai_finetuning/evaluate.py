"""Save complete direct-generation comparisons after training, including held-out tests."""

import argparse
import json
import re
from pathlib import Path

import torch

from . import WORKSPACE
from .data import evaluate_loss, load_examples
from .inference import sample_answer
from .train import load_base, sha256, write_json

PROBES = [
    "Explain LoRA.", "What is an RBF?", "What is a token?", "Define learning rate.",
    "What does attention do?", "What are embeddings?", "What is a training batch?", "What does a neural net learn?",
]


def repetition_fraction(text):
    words = re.findall(r"[a-z]+", text.lower())
    trigrams = list(zip(words, words[1:], words[2:]))
    return 0.0 if not trigrams else 1 - len(set(trigrams)) / len(trigrams)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-english-v1")
    parser.add_argument("--checkpoint", choices=("checkpoint.pt", "last-merged.pt"), default="checkpoint.pt")
    parser.add_argument("--reference-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = json.loads((args.run / "plan.json").read_text(encoding="utf-8"))
    base_path = Path(plan.get("base", str(WORKSPACE / "assignment1-basics/runs/som-curation-v1/models/A_baseline/seed-42/checkpoint.pt")))
    tokenizer_dir = Path(plan.get("tokenizer", str(WORKSPACE / "custom-data/ai-english/prepared")))
    if plan.get("base_sha256") and sha256(base_path) != plan["base_sha256"]:
        raise ValueError("The run's base checkpoint changed")
    baseline, tokenizer, model_config = load_base(base_path, tokenizer_dir)
    corpus = Path(plan.get("corpus", str(WORKSPACE / "custom-data/ai-english")))
    directory = corpus / "exports"
    for split, expected_hash in plan.get("data_sha256", {}).items():
        if sha256(directory / f"{split}.jsonl") != expected_hash:
            raise ValueError("Evaluation data no longer matches the training plan")
    train = load_examples(directory / "train.jsonl", tokenizer, model_config["context_length"])
    valid = load_examples(directory / "valid.jsonl", tokenizer, model_config["context_length"])
    test = load_examples(directory / "test.jsonl", tokenizer, model_config["context_length"])
    rows = [train[index] for index in (0, 24, 30, 57, 69, 81, 87, 90)] + valid + test
    training_prompts = {row["prompt"].lower(): row["response"] for row in train}
    rows += [{"id": f"probe{index + 1:02}",
              "split": "train_seen_probe" if prompt.lower() in training_prompts else "development_probe",
              "prompt": prompt, "response": training_prompts.get(prompt.lower())}
             for index, prompt in enumerate(PROBES)]
    models = [("baseline", baseline, None)]
    candidates = [(arm["name"], args.run / arm["name"]) for arm in plan["arms"]]
    for reference in args.reference_run:
        reference_plan = json.loads((reference / "plan.json").read_text(encoding="utf-8"))
        candidates.extend((f"{reference.name}/{arm['name']}", reference / arm["name"]) for arm in reference_plan["arms"])
    for name, path in candidates:
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        expected_hash = summary.get("final_checkpoint_sha256") if args.checkpoint == "last-merged.pt" else summary["selected_checkpoint_sha256"]
        if expected_hash and sha256(path / args.checkpoint) != expected_hash:
            raise ValueError("Selected checkpoint has changed")
        checkpoint = torch.load(path / args.checkpoint, map_location="cpu", weights_only=False)
        summary = {**summary, "evaluated_step": checkpoint["iteration"], "evaluated_checkpoint": args.checkpoint}
        model, _, _ = load_base(path / args.checkpoint, tokenizer_dir)
        models.append((name, model, summary))
    results = []
    model_metrics = {}
    for name, model, summary in models:
        print(f"Evaluating {name}", flush=True)
        model.eval()
        selected_results = []
        for row in rows:
            sample = sample_answer(model, tokenizer, row["prompt"])
            result = {"model": name, "id": row["id"], "split": row["split"], "prompt": row["prompt"],
                      "reference": row["response"], **sample, "temperature": 0.0, "seed": 43}
            results.append(result)
            selected_results.append(result)
        for row in rows[:8] + rows[-8:]:
            results.append({"model": name, "id": row["id"], "split": row["split"], "prompt": row["prompt"],
                            "reference": row["response"], **sample_answer(model, tokenizer, row["prompt"], temperature=0.3),
                            "temperature": 0.3, "seed": 43})
        pad_id = tokenizer.byte_to_id[b"<|endoftext|>"]
        model_metrics[name] = {
            "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "context_length": model.context_length,
            "validation_answer_loss": evaluate_loss(model, valid, 8, pad_id),
            "test_answer_loss": evaluate_loss(model, test, 8, pad_id),
            "greedy_empty_outputs": sum(not result["text"] for result in selected_results),
            "greedy_eos_outputs": sum(result["reason"] == "eos" for result in selected_results),
            "greedy_examples": len(selected_results),
            "mean_repeated_word_trigram_fraction": sum(repetition_fraction(result["text"]) for result in selected_results) / len(selected_results),
            "summary": summary,
        }
    write_json(args.run / "generation-comparison.json", results)
    write_json(args.run / "evaluation.json", {
        "single_seed_pilot": True, "model_seed": 42, "generation_seed": 43,
        "checkpoint_selection": "fixed_training_budget_final" if args.checkpoint == "last-merged.pt" else "validation_loss",
        "test_used_for_training_or_selection": False,
        "models": model_metrics, "greedy_max_new_tokens": 64,
        "notes": "Loss and repetition are diagnostics, not semantic accuracy. Development probes are inspection questions, not a general benchmark.",
    })
    lines = [f"# CPU 短英文 AI 问答微调：{args.run.name}", "",
             "直接调用手写 Transformer 自回归生成。未使用题库检索、答案替换或拒答门槛。", "",
             f"本轮微调分支从同一份 {sum(parameter.numel() for parameter in baseline.parameters()):,} 参数的手写 A1 基础模型开始，复用 {model_config['vocab_size']} 项 BPE、{model_config['context_length']} token 上下文。历史参考版本单独标注，架构和训练预算可能不同。",
             f"{len(train)} 条训练问答、12 条验证问答；本报告使用 {args.checkpoint}，训练全部结束后才读取 12 条测试问答用于最终生成对照。",
             "checkpoint.pt 保留验证损失最低版本；last-merged.pt 保留固定训练预算结束时的版本。部署检查还结合训练及开发观察题的直接生成，不用测试答案挑选模型。",
             f"这是 seed=42 的单次起步实验，不是论文规模复现。本轮各分支使用相同样例抽样顺序、步数与批大小；全参数学习率 {plan.get('full_lr') or 0.001}，适配器 {plan.get('adapter_lr') or 0.003}，均有预热及余弦衰减。历史参考保留各自原有训练设置。", "",
             "| 版本 | 模型参数 | 上下文 | 可训练参数 | 选中步数 | 验证答案损失 | 测试答案损失 | 运行秒数（含检查与样例） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, _, summary in models:
        metrics = model_metrics[name]
        lines.append(f"| {name} | {metrics['total_parameters']:,} | {metrics['context_length']} | {summary['trainable_parameters'] if summary else 0:,} | {summary['evaluated_step'] if summary else 0} | {metrics['validation_answer_loss']:.4f} | {metrics['test_answer_loss']:.4f} | {summary['elapsed_seconds'] if summary else 0:.1f} |")
    coverage = "Q/K/V、输出投影、前馈层与语言模型输出层" if plan.get("targets") == "all" else "Q/K/V"
    lines += ["", f"本轮适配范围：{coverage}。参数量见上表；分词器和基础架构一致。",
              "GenLoRA 使用每个因子独立的共享隐向量、2 组、15 个固定高斯中心、组内标准化及 SiLU 基函数。B 侧系数零初始化；初始输出与基础模型一致。推理导出为合并后的同构 Transformer。",
              "本地实现参照 [GenLoRA v3](https://arxiv.org/html/2602.05709v3) 和 [LoRA](https://arxiv.org/abs/2106.09685)。本实验关闭适配器 dropout，缩小分组数以适配教学模型；不将其结果当作原论文的性能结论。",
              "若本轮使用新增训练问法及更广的适配范围，不能将其相对第一轮的变化单独归因于适配器算法。", "",
              "## 完整生成对照", "", "下表均为 temperature=0、最多新增 64 token 的原始解码结果。train_seen 是训练中见过的题；valid/test 是分开的评估题；development_probe 是额外观察题。基线也使用相同的 User/Assistant 模板。",
              "损失下降不等同于事实正确或相关性通过；请结合全部输出判断。另保存 temperature=0.3 的已见题和额外观察题结果到 JSON。", ""]

    def escaped(text):
        return (text or "（空输出）").replace("|", "\\|").replace("\n", " / ").replace("\r", "")

    for row in rows:
        label = "train_seen" if row["split"] == "train" else row["split"]
        lines += [f"### {row['id']} · {label} · {row['prompt']}", "", "| 版本 | 生成结果 |", "| --- | --- |"]
        for name, _, _ in models:
            record = next(result for result in results if result["model"] == name and result["id"] == row["id"] and result["temperature"] == 0)
            lines.append(f"| {name} | {escaped(record['text'])} |")
        if row["response"]:
            lines += ["", f"参考答案：{row['response']}"]
        lines.append("")
    (args.run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in metric.items() if key != "summary"}
                      for name, metric in model_metrics.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
