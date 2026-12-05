"""Repeat the residual diagnostics on held-out subjects under three editors."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .config import load_models_config
from .eval_reference_base import evaluate_rows, generate_texts, stable_int
from .io import iter_jsonl, write_csv
from .modeling import load_causal_lm
from .paper_mechanism import (
    PROBE_LAYERS, behavior_masks, direction_scores, last_input_states, probe_accuracy, roc_scores,
)
from .paper_parameter_edits import BASE_MODEL, applied_batches, configure_editor, edit_batches
from .paper_repair_cohort import question_key
from .paper_replay import candidate_prompt, install_promptaug, load_adapter
from .paths import CONFIGS, MAIN_DATA
from .schema import PRESERVATION_GROUPS

METHODS = ("PromptAug", "ROME", "EAMET")
SEED = 421


def diagnostic_cohort(data, cohort, n_subjects):
    with cohort.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    subjects = sorted({record["subject_id"] for record in records},
                      key=lambda subject: stable_int(("cross-method", SEED, subject)))[:n_subjects]
    discovery = set(subjects[::2])
    subjects = set(subjects)
    records = [record for record in records if record["subject_id"] in subjects]
    ids = {record["id"] for record in records}
    preservation = {}
    source = {}
    with cohort.with_name("preservation_cohort.csv").open(newline="", encoding="utf-8") as stream:
        controls = {record["id"] for record in csv.DictReader(stream)}
    for row in iter_jsonl(data):
        if row["id"] in ids:
            source[row["id"]] = row
        if row["id"] in controls:
            key = question_key(row["lang"], row["x_original"]), row["y_original_entity_id"]
            preservation[key] = row

    by_case = {}
    for record in records:
        case = record["case_key"]
        row = source[record["id"]]
        if record["group"] == "original_repair":
            key = question_key(row["lang"], row["x_original"]), row["y_original_entity_id"]
            row = preservation.get(key)
        if row is not None:
            by_case.setdefault(case, []).append((row, record["subject_id"] in discovery))
    return by_case


def capture(model, tokenizer, rows, method):
    prompts = [candidate_prompt(row, "P0") for row in rows]
    texts = generate_texts(model, tokenizer, prompts, 8, 24)
    tokenizer.padding_side = "left"
    states = last_input_states(model, tokenizer, prompts, 8, PROBE_LAYERS)
    return evaluate_rows(rows, texts, method, "cross_method"), states



def save_capture_chunk(folder, last_batch, chunk):
    indices, frames, states = zip(*chunk)
    path = folder / f"{last_batch:04}.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez(output, index=np.concatenate(indices),
                 responses=pd.concat(frames, ignore_index=True).to_json(orient="records", force_ascii=False),
                 states=np.concatenate(states).astype(np.float16))
    temporary.replace(path)


def read_capture_chunks(folder):
    recorded = []
    last_batch = 0
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as chunk:
            frame = pd.read_json(StringIO(chunk["responses"].item()), orient="records")
            recorded.append((chunk["index"], frame, chunk["states"]))
        last_batch = int(path.stem)
    return recorded, last_batch


def collect(args, by_case):
    torch.manual_seed(SEED)
    model, tokenizer = load_causal_lm(args.checkpoint or BASE_MODEL, "float16", args.device)
    order = [(case, row["id"]) for case, entries in by_case.items() for row, _ in entries]
    positions = {item: index for index, item in enumerate(order)}
    recorded = []
    if args.method == "PromptAug":
        config = load_models_config()
        install_promptaug(model, {**config["promptaug"], **config["diagnostic_promptaug"]})
        load_adapter(model, args.adapter)
        model.eval()
        rows = [row for entries in by_case.values() for row, _ in entries]
        frame, states = capture(model, tokenizer, rows, args.method)
        recorded.append((list(range(len(rows))), frame, states))
    else:
        name = "rome_hparams.json" if args.method == "ROME" else "eamet_qwen1p5b.yaml"
        apply, hparams = configure_editor(args.easyedit, args.method, CONFIGS / "easyedit" / name,
                                          args.stats_dir, args.device, args.data)
        batches = [(requests, rows) for requests, rows in edit_batches(args.data, args.cohort, 8, args.method)
                   if any(request["case_id"] in by_case for request in requests)]
        folder = args.output / f"{args.method}_batches"
        first_batch = 0
        if args.resume:
            folder.mkdir(parents=True, exist_ok=True)
            recorded, first_batch = read_capture_chunks(folder)
        pending = []
        for index, requests, _, _ in applied_batches(
                model, tokenizer, apply, hparams, batches, args.method, first_batch):
            model.eval()
            items = [(request["case_id"], row) for request in requests
                     for row, _ in by_case.get(request["case_id"], ())]
            frame, states = capture(model, tokenizer, [row for _, row in items], args.method)
            pending.append(([positions[case, row["id"]] for case, row in items], frame, states))
            if args.resume and (len(pending) == 10 or index == len(batches)):
                save_capture_chunk(folder, index, pending)
                recorded.extend(pending)
                pending.clear()
            if index == 1 or index % 20 == 0 or index == len(batches):
                print(f"{args.method}: captured {index}/{len(batches)} edit batches", flush=True)
        recorded.extend(pending)

    indices = np.concatenate([np.asarray(index) for index, _, _ in recorded])
    if not np.array_equal(np.sort(indices), np.arange(len(order))):
        raise ValueError("Residual capture must cover each selected edit/query pair once")
    sort = np.argsort(indices)
    frame = pd.concat([frame for _, frame, _ in recorded], ignore_index=True).iloc[sort]
    states = np.concatenate([states for _, _, states in recorded])[sort]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / f"{args.method}_responses.csv", frame)
    np.save(args.output / f"{args.method}_residuals.npy", states.astype(np.float16))



def validation_bootstrap(by_case, discovery):
    subjects = np.array([case.split("::", 1)[0] for case, entries in by_case.items() for _ in entries])
    clusters = [np.flatnonzero((subjects == subject) & ~discovery)
                for subject in np.unique(subjects[~discovery])]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(clusters), size=(1000, len(clusters)))
    return [np.concatenate([clusters[index] for index in draw]) for draw in draws]


def transfer_intervals(samples, structural, correct, overrepair, margins):
    estimates = {"Margin": [], "Overrepair": []}
    for sample in samples:
        chosen = sample[structural[sample]]
        scores = margins[chosen]
        for metric, labels, values in (("Margin", correct[chosen], scores),
                                       ("Overrepair", overrepair[chosen], -scores)):
            if labels.any() and not labels.all():
                estimates[metric].append(roc_auc_score(labels, values))
    return {f"{name}_{tail}": value for name, values in estimates.items() if values
            for tail, value in zip(("low", "high"), np.percentile(values, [2.5, 97.5]))}


def summarize(output, by_case):
    rows = [row for entries in by_case.values() for row, _ in entries]
    discovery = np.array([split for entries in by_case.values() for _, split in entries])
    frames = {name: pd.read_csv(output / f"{name}_responses.csv") for name in METHODS}
    states = {name: np.load(output / f"{name}_residuals.npy").astype(np.float32) for name in METHODS}
    axes = {name: direction_scores(frames[name], states[name], discovery) for name in METHODS}
    samples = validation_bootstrap(by_case, discovery)
    probes = []
    counts = []
    metrics = []
    geometry = []
    for target in METHODS:
        frame = frames[target]
        probe = probe_accuracy(rows, frame, states[target], discovery, PROBE_LAYERS)
        probes.append(probe.assign(method=target))
        correct, failed, overrepair = behavior_masks(frame)
        preserved = frame["group"].isin(PRESERVATION_GROUPS) & frame["correct"].eq(1)
        for split, mask in (("discovery", discovery), ("validation", ~discovery)):
            counts.append({"method": target, "split": split, "n": mask.sum(),
                           "correct": (mask & correct).sum(), "overrepair": (mask & overrepair).sum(),
                           "correct_preservation": (mask & preserved).sum()})
        for source in METHODS:
            for index, layer in enumerate(PROBE_LAYERS):
                directions = [array[index] for array in axes[source]]
                measures = roc_scores(frame, states[target][:, index], directions, ~discovery)
                unit_states = states[target][:, index]
                unit_states = unit_states / np.maximum(np.linalg.norm(unit_states, axis=1, keepdims=True), 1e-6)
                map_axis, magnet_axis = [axis / max(np.linalg.norm(axis), 1e-6) for axis in directions]
                map_cosine = unit_states @ map_axis
                magnet_cosine = unit_states @ magnet_axis
                margins = map_cosine - magnet_cosine
                if source == target:
                    for name, mask in (("correct_structural", correct), ("overrepair", overrepair),
                                       ("other_structural_error", failed & ~overrepair)):
                        validation = mask & ~discovery
                        geometry.append({"method": target, "layer": layer, "group": name,
                                         "n": validation.sum(), "cos_map": map_cosine[validation].mean(),
                                         "cos_magnet": magnet_cosine[validation].mean()})
                target_map, target_magnet = [array[index] / max(np.linalg.norm(array[index]), 1e-6)
                                             for array in axes[target]]
                correct_margin = margins[correct & ~discovery].mean()
                overrepair_margin = margins[overrepair & ~discovery].mean()
                if layer == 23:
                    measures.update(transfer_intervals(
                        samples, (correct | failed).to_numpy(), correct.to_numpy(), overrepair.to_numpy(), margins,
                    ))
                metrics.append({"source": source, "target": target, "layer": layer, **measures,
                                "correct_margin": correct_margin, "overrepair_margin": overrepair_margin,
                                "margin_gap": correct_margin - overrepair_margin,
                                "map_axis_cosine": map_axis @ target_map,
                                "magnet_axis_cosine": magnet_axis @ target_magnet})
    write_csv(output / "cross_method_probes.csv", pd.concat(probes, ignore_index=True))
    write_csv(output / "cross_method_counts.csv", pd.DataFrame(counts))
    write_csv(output / "cross_method_transfer.csv", pd.DataFrame(metrics))
    write_csv(output / "cross_method_geometry.csv", pd.DataFrame(geometry))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "summarize"))
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--easyedit", type=Path)
    parser.add_argument("--stats-dir", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--subjects", type=int, default=120)
    parser.add_argument("--resume", action="store_true", help="Save and resume completed weight-edit batches.")
    args = parser.parse_args()
    by_case = diagnostic_cohort(args.data, args.cohort, args.subjects)
    print(f"{len(by_case)} repair cases, {sum(map(len, by_case.values()))} queries", flush=True)
    if args.method == "summarize":
        summarize(args.output, by_case)
    else:
        collect(args, by_case)


if __name__ == "__main__":
    main()
