# Repair Attractors: When Factual Repair Learns Answer Shortcuts Instead of Relations

Experiment code and datasets for the paper.

## Setup

Use Python 3.10 or later with a CUDA-enabled GPU.

```bash
python -m pip install -r requirements.txt
```

## Datasets

The main benchmark contains 75,000 Wikidata-based factual-repair queries in five languages. The full run downloads the benchmark automatically. For a manual download, save the file as `data/benchmark/main_counterfactual_5lang.jsonl`. The supplementary datasets and the list of diagnostic training examples are in `data/external/`. [Download the benchmark from Hugging Face](https://huggingface.co/datasets/anonymous-769/repair-attractors/resolve/3158166580d46cf387643ec20db35b81e4456878/main_counterfactual_5lang.jsonl)

## Run

### Paper experiments

From the repository root, run

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/full_reproduce.sh
```

The script trains PromptAug on Qwen2.5-1.5B, Qwen2.5-7B, and Llama-3.2-3B, runs ROME, MEMIT, EAMET, and SPHERE, and evaluates relation-scoped decoding (RSD). It also runs the mechanism and supplementary experiments.

| Results | Output |
| --- | --- |
| Tables 1–2 and A1–A14 | `outputs/from_dataset/tables/` |
| Figures 4–5 | `outputs/from_dataset/figures/promptaug_only/` |
| Figure 6 and appendix plots | `outputs/from_dataset/figures/` |
| Cross-editor probes and direction transfer | `outputs/from_dataset/runs/cross_method/` |

Set `BENCHMARK` to use a local copy of the benchmark. For local pretrained weights, set `MODEL_ROOT` to a directory containing `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, and `Llama-3.2-3B-Instruct`.

### Mechanism figures

To generate Figures 4–5 independently, place the benchmark at the path below and run

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m repair_attractors.paper_mechanism \
  --diagnostics-only \
  --data data/benchmark/main_counterfactual_5lang.jsonl \
  --output outputs/mechanism
```

This command trains the diagnostic PromptAug adapter and generates the probe, residual-state, and token-patching plots in `outputs/mechanism/figures/promptaug_only/`.

## License

[Apache License 2.0](LICENSE)
