"""Evaluate Base and the benchmark PromptAug adapter on the Table 1 questions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .camera_ready import generation_metrics
from .config import load_models_config
from .eval_reference_base import evaluate_rows, generate_texts, make_original_repair
from .io import iter_jsonl, write_jsonl
from .modeling import load_causal_lm
from .paper_replay import candidate_prompt, install_promptaug, load_adapter
from .paths import CONFIGS, MAIN_DATA, PAPER_OUTPUTS


COHORT = PAPER_OUTPUTS / "runs" / "repair_methods" / "cohort.csv"


def evaluation_rows(data, cohort):
    with cohort.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    ids = {record["id"] for record in records}
    rows = {row["id"]: row for row in iter_jsonl(data) if row["id"] in ids and row["split"] == "test"}
    return [
        make_original_repair(rows[record["id"]]) if record["group"] == "original_repair"
        else rows[record["id"]]
        for record in records
    ]


def evaluate(model, tokenizer, rows, method, output, batch_size):
    model.eval()
    prompts = [candidate_prompt(row, "P0") for row in rows]
    texts = generate_texts(model, tokenizer, prompts, batch_size, 24)
    result = evaluate_rows(rows, texts, method, "repair_methods")
    write_jsonl(output, result.to_dict("records"))
    print(method, generation_metrics(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--config", type=Path, default=CONFIGS / "models.yaml")
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "runs" / "repair_methods")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    config = load_models_config(args.config)
    rows = evaluation_rows(args.data, args.cohort)
    model, tokenizer = load_causal_lm(
        args.base_model or config["models"]["qwen1p5b"]["hf_name"], "float16", args.device,
    )
    evaluate(model, tokenizer, rows, "Base model", args.output / "base_rows.jsonl", args.batch_size)
    if args.adapter is not None:
        install_promptaug(model, config["promptaug"])
        load_adapter(model, args.adapter)
        evaluate(model, tokenizer, rows, "PromptAug", args.output / "promptaug_rows.jsonl", args.batch_size)


if __name__ == "__main__":
    main()
