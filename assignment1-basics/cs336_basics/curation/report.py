"""Write a reviewable experiment report without inventing human precision labels."""

from pathlib import Path

import numpy as np

LABELS = {
    "A_baseline": "A：过滤＋字符串去重",
    "B_som_dedup": "B：A＋SOM 语义去重",
    "C_som_balanced": "C：A＋SOM 均衡采样",
    "D_som_combined": "D：语义去重＋均衡采样",
    "R_random_matched": "R：与 C 同数量的随机采样",
    "K_kmeans_dedup": "K：普通 K-means 语义去重",
}


def write_report(root, stats, data_stats, results, protocol):
    root = Path(root)
    selected = stats["calibration"]["selected_threshold"]
    lines = [
        "# SOM 语料筛选与 A1 对照实验",
        "",
        "本实验在现有 CPU 环境执行，使用固定 BGE 编码器筛选训练语料，之后从随机初始化训练 A1 模型。原有模型和原始语料未覆盖。",
        "",
        "## 数据与实验控制",
        "",
        f"- 原始非空文档片段：{stats['corpus']['raw_nonempty']}；排除不完整尾段：{stats['corpus']['truncated_tail']}。",
        f"- 训练文档：{stats['training_documents']}；固定验证文档：{stats['validation_documents']}。",
        "- BGE 嵌入、PCA 和 SOM 仅使用训练分区；验证文档不参与拟合或筛选。",
        "- BPE 仅在 A 的训练文本上学习，所有组复用同一词表；已核对词表、merges 和验证 token 文件的 SHA256 一致。",
        f"- 模型：172,352 参数的 A1 Transformer；每组 {protocol['steps']} 步、batch 8、上下文 64。",
        f"- 每个随机种子的训练预算：{protocol['steps'] * 8 * 64:,} tokens；种子：{protocol['seeds']}。",
        "- 架构、优化器、学习率调度、验证批次和生成参数保持一致。筛选比例改变唯一文本数量，不改变训练 token 预算。",
        "",
        "## 筛选结果",
        "",
        "| 组别 | 保留文档 | 排除文档 | 训练文件 token 数 | SOM 网格覆盖 | 占用熵 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in data_stats.items():
        lines.append(
            f"| {LABELS[name]} | {row['documents']} | {row['removed']} | {row['train_tokens']:,} | {row['occupied_nodes']} | {row['normalized_entropy']:.3f} |"
        )
    lines += [
        "",
        "占用熵仅描述网格上的分布均衡程度，不代表语料质量或真实主题覆盖。R 用于区分“均衡采样”与“单纯减少文档数量”的效果；K 用于检验 SOM 拓扑是否优于普通聚类。",
        "",
        "## 嵌入与 SOM",
        "",
        f"- 编码器：`{protocol['model']}`；固定 revision：`{protocol['revision']}`。",
        f"- 原始嵌入：{stats['embedding']['dimensions']} 维；超过窗口的 {stats['embedding'].get('chunked_documents', 0)} 篇文档按 token 分块、加权池化。",
        f"- PCA：{protocol['pca_dimensions']} 维；训练样本 {protocol['sample_size']}；解释方差比例 {stats['som']['pca_explained_variance']:.3f}。",
        f"- SOM：{protocol['grid']}×{protocol['grid']}；{protocol['som_epochs']} 个批量 epoch；高斯邻域，学习率 0.5→0.05，半径网格宽度/2→1。",
        f"- 平均量化误差：{stats['som']['mean_quantization_error']:.4f}；拓扑误差：{stats['som']['topographic_error']:.3f}。",
        "- 本实现使用 PyTorch 批量 SOM，支持 CPU/CUDA；未把 aweSOM 的 GPU SCE 当作 GPU SOM。",
        "- 高量化误差只供检查，未据此删除文档。PCA 向量用于分区，最终余弦复核使用原始 BGE 向量。",
        "",
        "## 去重审计",
        "",
        f"- 相似度阈值下限：{protocol['threshold_floor']}；20 对人工编写的合成诊断文本给出的保守阈值：{selected:.6f}。",
        "- 合成对并非 TinyStories 人工标注集。真实误删率与真实重复召回率仍未知，不能从合成对的结果直接推断。",
        "- 数字、名字／姓名出现顺序、否定或时间表达不一致时禁止自动删除；这些规则是保护性启发式，不等于语义等价证明，会漏掉一些被动改写。",
        "- 每篇待删除文本直接匹配一篇已保留代表，不使用相似关系的传递闭包。",
        f"- SOM 候选：{stats.get('semantic_candidates', stats['semantic_removed'])}；按审核标签实际删除：{stats['semantic_removed']}。K-means 实际删除：{stats['kmeans_removed']}。",
        "- 默认只提出候选，未经明确 true 标签的文本不会从训练组删除；合成诊断通过不能替代正文复核。",
        f"- 候选检索执行 {stats['candidates']['candidate_dot_products']:,} 次向量点积；复核候选 {stats['candidates']['shortlisted_pairs']:,} 对。",
        f"- 候选池上限 {protocol['pool_limit']}，每篇最多 {protocol['top_k']} 候选；{stats['candidates']['pool_sampled_queries']} 个查询使用采样候选池。",
        "- 限制候选池会降低漏检保证。这里没有声称无损召回或整个语义去重严格为 O(N)。",
        f"- 抽样全局检索审计：{stats['candidate_recall']}。它衡量阈值＋保护规则定义的候选召回，不是人工重复标签上的召回。",
        "- `audit/candidate-review.jsonl`：真实语料高相似对，`human_duplicate_label` 留空，供人工判断。",
        "- `audit/proposed-removals.jsonl`：完整候选文本、拟保留代表与理由，human_duplicate_label 默认 null。",
        "- `audit/calibration/calibration.json`：合成诊断对、相似度、保护规则与阈值扫描。",
        "- 高相似候选也可能有不同情节或事实，未审阅的候选必须保留；正文见审阅文件。",
        "",
        "## A1 模型结果",
        "",
    ]
    if results:
        baseline = {r["seed"]: r["final_validation_loss"] for r in results["A_baseline"]}
        lines += [
            "| 组别 | 验证损失均值 | 种子标准差 | 困惑度（由均值换算） | 相对 A 的平均损失变化 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, runs in results.items():
            losses = np.array([row["final_validation_loss"] for row in runs])
            delta = np.mean([row["final_validation_loss"] - baseline[row["seed"]] for row in runs])
            spread = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
            lines.append(
                f"| {LABELS[name]} | {losses.mean():.4f} | {spread:.4f} | {np.exp(losses.mean()):.2f} | {delta:+.4f} |"
            )
        lines += [
            "",
            "损失变化为负表示本次固定验证集上更低。样本小、训练预算短，种子数量有限；结果不证明对完整数据集或大模型有效。",
            "如果审核标签未批准任何删除，B/K 与 A、D 与 C 的 token 数据相同。程序验证配置和文件指纹后复用对应检查点，并在 reuse-provenance.json 中记录来源；这些行不代表新的独立实验。",
            "",
            "- `training-results.json`：每组、每个种子的完整结果。",
            "- `models/<组别>/seed-<种子>/`：检查点、配置、训练曲线数据和第一个种子的生成样例。",
            "- `models/A_baseline/seed-42/` 是扩展语料后的新基线；旧演示模型仍在 `runs/cpu-demo-final/`。",
        ]
    else:
        lines.append("本次仅完成语料筛选，尚未运行对照训练。")
    lines += [
        "",
        "## 复现",
        "",
        "在已激活的 WSL 环境、`assignment1-basics` 目录中执行：",
        "",
        "```bash",
        "python -m cs336_basics.curation.pipeline --output runs/som-curation-v1",
        "```",
        "",
        "同一协议下可复用嵌入缓存、已完成的训练和未完成的检查点。改变网格、阈值或预算时使用新的输出目录，避免混用结果。",
        "",
        "迁移到 Assignment4 时可保留嵌入、PCA、SOM、候选检索与审计模块，把文本读写接到已有过滤链条之后。正式 A4 的训练配置、评测与作业约束需要另行对齐。",
        "",
        "方法参考：[BGE 模型卡](https://huggingface.co/BAAI/bge-small-en-v1.5)、[aweSOM](https://github.com/tvh0021/aweSOM)、[SemDeDup](https://arxiv.org/abs/2303.09540)。",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
