# [ICLR 2026] From Abstract to Contextual: What LLMs Still Cannot Do in Mathematics

<p align="center">
  <a href="https://arxiv.org/abs/2601.23048"><img src="https://img.shields.io/badge/Paper-ICLR%202026-blue" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/bwcao/ContextMATH"><img src="https://img.shields.io/badge/Dataset-HuggingFace-yellow" alt="Dataset"></a>
</p>

> **Paper**: [From Abstract to Contextual: What LLMs Still Cannot Do in Mathematics](https://arxiv.org/abs/2601.23048)  
> Accepted at **ICLR 2026**.

## 📌 Introduction

Large Language Models (LLMs) have demonstrated impressive capabilities on abstract mathematical benchmarks, yet their performance often degrades significantly when problems are embedded in real-world, narrative contexts. This repository introduces **ContextMATH**, a benchmark and toolkit designed to systematically evaluate this gap.

ContextMATH probes the contextual mathematical reasoning of LLMs by programmatically transforming standard math problems into two narrative variants:
*   **Scenario Grounding (SG)**: Embeds the problem in a realistic story.
*   **Complexity Scaling (CS)**: Conceals explicit conditions as sub-problems requiring extra inference steps.

This repository provides the full dataset and the code to reproduce our data generation pipeline, model evaluation, and results analysis.

![ContextMATH Overview](figs/example.png)

## ✨ Features

-   🔬 **Systematic Data Generation**: Tools to transform abstract math problems from benchmarks like AIME and MATH-500 into contextual variants, while preserving the core mathematical logic.
-   🚀 **High-Performance Inference**: Leverages `vLLM` for fast and efficient batch inference to evaluate your own models on the ContextMATH benchmark.
-   📊 **Automated Analysis & Scoring**: Scripts to automatically parse model outputs, score them for correctness, and aggregate performance metrics.

## 📁 Repository Structure

```
ContextMATH/
├── data/
│   ├── AIME 2024/
│   │   ├── SG.jsonl        # Scenario Grounding variant
│   │   ├── SG_2.jsonl      # SG variant 2 (robustness check)
│   │   ├── SG_3.jsonl      # SG variant 3 (robustness check)
│   │   └── CS.jsonl        # Complexity Scaling variant
│   ├── AIME 2025/
│   │   ├── SG.jsonl
│   │   └── CS.jsonl
│   └── MATH-500/
│       └── SG.jsonl
├── prompts/                # Prompt templates for generation & verification
├── scripts/
│   └── sampling_new_model.sh   # Batch inference runner
└── src/
    ├── generate_contextual_data.py  # Data generation pipeline
    ├── vllm_inference.py            # vLLM batch inference
    ├── analyze_results.py           # Scoring & result aggregation
    └── metrics.py                   # Answer matching utilities
```

## 📊 Benchmark Results

Our evaluation reveals a consistent and significant performance drop across all models when faced with contextual challenges.

#### Performance of Proprietary Models (Abridged from Table 1)

Accuracy (%) on AIME 2024 and AIME 2025. Parentheses show the relative drop from the original (`Ori`) version.

| Model             | AIME 2024 Ori | AIME 2024 SG | AIME 2024 CS | AIME 2025 Ori | AIME 2025 SG | AIME 2025 CS |
| ----------------- | :-----------: | :----------: | :----------: | :-----------: | :----------: | :----------: |
| GPT-5             |      90.0     | 83.3 (-7%)   | 80.0 (-11%)  |      90.0     | 80.0 (-11%)  | 66.7 (-26%)  |
| R1 (20250528)     |      93.3     | 70.0 (-25%)  | 66.7 (-29%)  |      86.7     | 73.3 (-15%)  | 53.3 (-38%)  |
| Gemini 2.5 Pro    |      83.3     | 73.3 (-12%)  | 76.7 (-8%)   |      83.3     | 56.7 (-32%)  | 50.0 (-40%)  |
| Doubao-1.5-thinking-pro (20250415) | 90.0 | 70.0 (-22%) | 56.7 (-37%) | 76.7 | 53.3 (-30%) | 43.3 (-43%) |

#### Performance of Open-Source Models (Representative Summary from Table 2)

Accuracy (%) showing the performance drop from Original (`Ori`) to Complexity Scaling (`CS`).

| Model                   | AIME 2024 (Ori → CS)  | AIME 2025 (Ori → CS)  | MATH-500 (Ori → SG) |
| ----------------------- | :-------------------: | :-------------------: | :-----------------: |
| Qwen3-1.7B              |    46.2% → 12.5%    |    34.6% → 11.2%    |   84.1% → 67.4%   |
| Qwen3-4B                |    70.4% → 34.6%    |    64.2% → 33.8%    |   90.9% → 78.8%   |
| Qwen3-8B                |    73.8% → 42.9%    |    64.6% → 35.8%    |   91.0% → 81.0%   |
| AReaL-boba-2-8B         |    74.2% → 41.7%    |    67.9% → 37.1%    |   91.8% → 82.0%   |
| Qwen3-14B               |    80.0% → 50.8%    |    72.9% → 42.1%    |   92.6% → 81.9%   |
| AReaL-boba-2-14B        |    82.9% → 53.8%    |    73.3% → 39.2%    |   91.9% → 82.9%   |
| Qwen3-32B               |    81.2% → 57.1%    |    70.0% → 45.0%    |   92.1% → 82.7%   |
| AReaL-boba-2-32B        |    81.7% → 58.3%    |    77.1% → 43.8%    |   92.3% → 82.9%   |

We analyze the reasons behind these results and explore training methods to improve performance. For a detailed analysis, please refer to our [paper](https://arxiv.org/abs/2601.23048).

---

## 🚀 Getting Started

### Prerequisites

-   Python 3.9+
-   [vLLM](https://github.com/vllm-project/vllm) (`pip install vllm`)

### Usage

#### Step 1: Running Inference

To evaluate a model on the ContextMATH benchmark, use the `vLLM` inference script.

```bash
bash scripts/sampling_new_model.sh <output_dir_name> <path_to_your_model>
```

-   `<output_dir_name>`: A name for the output directory that will be created under `./output/sampling_results/`.
-   `<path_to_your_model>`: The local path of the model to evaluate.

The script runs 16 independent sampling passes (seeds 0–15) over all dataset splits (SG, CS, and the three AIME 2024 SG variants) and writes one JSONL file per run.

#### Step 2: Analyzing Results

After inference is complete, score the generated outputs.

```bash
python src/analyze_results.py ./output/sampling_results/<output_dir_name>
```

The script processes all `.jsonl` files in the directory, calculates per-run accuracy, and prints a performance summary table.  For AIME 2024, it also reports the average score across the three SG variants.

### (Optional) Generating New Data

To reproduce our data generation pipeline or create your own contextual variants, configure your Azure OpenAI credentials in `src/generate_contextual_data.py`, then run:

```bash
python src/generate_contextual_data.py <input_data_path> <output_path>
```

The script supports resuming interrupted runs — already-processed samples are skipped automatically.

## 📄 Citation

If you find ContextMATH useful in your research, please cite our paper:

```bibtex
@article{cao2026abstract,
  title={From Abstract to Contextual: What LLMs Still Cannot Do in Mathematics},
  author={Cao, Bowen and Zhang, Dongdong and Li, Yixia and Liu, Junpeng and Huang, Shijue and Shi, Chufan and Lu, Hongyuan and Wu, Yaokang and Chen, Guanhua and Lam, Wai and others},
  journal={arXiv preprint arXiv:2601.23048},
  year={2026}
}
```
