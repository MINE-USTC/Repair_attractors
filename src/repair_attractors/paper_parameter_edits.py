"""Apply EasyEdit baselines and score the shared Table 1 cohort."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType

import torch
import yaml

from .eval_reference_base import evaluate_rows, generate_texts, stable_int
from .modeling import load_causal_lm
from .paper_repair_methods import evaluation_rows
from .paper_replay import candidate_prompt
from .paths import MAIN_DATA, PAPER_OUTPUTS


BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
METHODS = {
    "ROME": ("rome", "ROMEHyperParams", "apply_rome_to_model"),
    "MEMIT": ("memit", "MEMITHyperParams", "apply_memit_to_model"),
    "EAMET": ("eamet", "EAMETHyperParams", "apply_eamet_to_model"),
    "SPHERE": ("SPHERE", "SPHEREHyperParams", "apply_SPHERE_to_model"),
}


def load_editor(root, method):
    # Import the algorithm without initializing EasyEdit's optional editors.
    package = root / "easyeditor"
    for name, directory in (("easyeditor", package), ("easyeditor.models", package / "models")):
        module = sys.modules.setdefault(name, ModuleType(name))
        module.__path__ = [str(directory)]
    name, hparams, apply = METHODS[method]
    editor = import_module(f"easyeditor.models.{name}")
    return getattr(editor, hparams), getattr(editor, apply)


def edit_request(key, row):
    query = row["x_original"]
    aliases = row["sample"]["entity_aliases"]
    candidates = [alias for language in (row["lang"], "en", "zh", "it", "ja", "ar", "es")
                  for alias in aliases.get(language, ()) if alias]
    text = query + "\n" + row["sample"]["query_x"]
    subject = next((alias for alias in sorted(set(candidates), key=lambda alias: (-len(alias), alias))
                    if re.search(r"\b" + re.escape(alias) + r"\b", text)), candidates[0])
    prompt = candidate_prompt(row, "P0")
    template = prompt.replace(subject, "{}", 1) if subject in prompt else prompt + "\nSubject: {}"
    return {"case_id": key, "prompt": template, "subject": subject,
            "target_new": row["y_original_alias"], "ground_truth": "<|endoftext|>"}


def edit_batches(data, cohort, batch_size, method=None):
    with cohort.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    originals, subjects = {}, {}
    queries = defaultdict(list)
    for record, row in zip(records, evaluation_rows(data, cohort)):
        key = record["case_key"]
        queries[key].append(row)
        if record["group"] == "original_repair":
            originals[key] = row
            subjects[key] = record["subject_id"]

    ordered = sorted(originals, key=lambda key: stable_int((421, key)))
    if method == "ROME":
        return [([edit_request(key, originals[key])], queries[key]) for key in ordered]

    by_subject = defaultdict(list)
    for key in ordered:
        by_subject[subjects[key]].append(key)
    batches = []
    for index in range(max(map(len, by_subject.values()))):
        keys = [subject_keys[index] for subject_keys in by_subject.values() if index < len(subject_keys)]
        for start in range(0, len(keys), batch_size):
            batch = keys[start:start + batch_size]
            batches.append(([edit_request(key, originals[key]) for key in batch],
                            [row for key in batch for row in queries[key]]))
    return batches


def run_edits(model, tokenizer, apply, hparams, batches, method, output, first_batch=0):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if first_batch else "w", encoding="utf-8") as handle:
        for index, requests, rows, started in applied_batches(
                model, tokenizer, apply, hparams, batches, method, first_batch):
            prompts = [candidate_prompt(row, "P0") for row in rows]
            texts = generate_texts(model, tokenizer, prompts, len(prompts), 24)
            results = evaluate_rows(rows, texts, method, "repair_methods")
            for record in results.to_dict("records"):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index <= 3 or index % 20 == 0 or index == len(batches):
                print(f"{method}: batch {index}/{len(batches)}, {len(requests)} edits, "
                      f"{time.monotonic() - started:.1f}s for this batch", flush=True)


def applied_batches(model, tokenizer, apply, hparams, batches, method, first_batch=0):
    weights = [model.get_parameter(hparams.rewrite_module_tmp.format(layer) + ".weight")
               for layer in hparams.layers]
    originals = [weight.detach().cpu().clone() for weight in weights]
    options = {"reset_cache": True} if method == "SPHERE" else {}
    for index, (requests, rows) in enumerate(batches[first_batch:], first_batch + 1):
        started = time.monotonic()
        try:
            tokenizer.padding_side = "right"
            apply(model, tokenizer, requests, hparams, **options)
            yield index, requests, rows, started
        finally:
            with torch.no_grad():
                for weight, original in zip(weights, originals):
                    weight.copy_(original)
            tokenizer.padding_side = "left"


def configure_editor(easyedit, method, hparams_path, stats_dir, device, data):
    os.environ["REPAIR_ATTRACTORS_BENCHMARK"] = str(data.resolve())
    hparams_type, apply = load_editor(easyedit, method)
    values = hparams_type.construct_float_from_scientific_notation(yaml.safe_load(hparams_path.read_text()))
    values["stats_dir"] = str(stats_dir)
    values["device"] = int(device.rsplit(":", 1)[-1])
    return apply, hparams_type(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--easyedit", type=Path, required=True)
    parser.add_argument("--hparams", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "runs" / "repair_methods")
    parser.add_argument("--stats-dir", type=Path, default=PAPER_OUTPUTS / "runs" / "easyedit_stats")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    apply, hparams = configure_editor(args.easyedit, args.method, args.hparams, args.stats_dir,
                                      args.device, args.data)
    if args.method == "SPHERE":
        args.output.mkdir(parents=True, exist_ok=True)
        hparams.P_loc = str(args.output / "sphere_null_space_project.pt")
    batches = edit_batches(args.data, args.cohort, args.batch_size, args.method)
    torch.manual_seed(421)
    model, tokenizer = load_causal_lm(args.base_model, "float16", args.device)
    run_edits(model, tokenizer, apply, hparams, batches, args.method,
              args.output / f"{args.method.lower()}_rows.jsonl")


if __name__ == "__main__":
    main()
