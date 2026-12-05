"""Run the residual-state diagnostics and token interventions on PromptAug."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from .camera_ready import replay_selections
from .config import load_models_config
from .eval_reference_base import (
    evaluate_rows, generate_texts, iter_entity_aliases, make_original_repair, stable_int,
)
from .io import iter_jsonl, write_csv
from .modeling import load_causal_lm
from .paper_data import CASE_ID, currency_rows, has_surface_conflict
from .paper_replay import candidate_prompt, install_promptaug, load_adapter, remove_promptaug, save_adapter
from .paths import CONFIGS, DATA, MAIN_DATA, PAPER_OUTPUTS
from .schema import PRESERVATION_GROUPS, STRUCTURAL_GROUPS, attr_answer, gold_answer
from .train_promptaug import fit_promptaug, training_rows


PROBE_LAYERS = (0, 4, 8, 12, 16, 20, 23, 27)
PATCH_LAYERS = (8, 12, 16, 20, 23, 27)


@torch.inference_mode()
def cache_states(model, tokenizer, rows, batch_size, deduplicate=False):
    prompts = [candidate_prompt(row, "P0") for row in rows]
    unique_prompts = list(dict.fromkeys(prompts)) if deduplicate else prompts
    outputs = generate_texts(model, tokenizer, unique_prompts, batch_size, 16)
    residuals = last_input_states(model, tokenizer, unique_prompts, batch_size)
    if deduplicate:
        lookup = {prompt: i for i, prompt in enumerate(unique_prompts)}
        indices = [lookup[prompt] for prompt in prompts]
        outputs = [outputs[i] for i in indices]
        residuals = residuals[indices]
    return evaluate_rows(rows, outputs, "PromptAug", "mechanism"), residuals


@torch.inference_mode()
def last_input_states(model, tokenizer, prompts, batch_size, layers=None):
    states = []
    last_block = []

    def capture(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        last_block.append(hidden[:, -1])

    hook = model.model.layers[-1].register_forward_hook(capture)
    try:
        for start in range(0, len(prompts), batch_size):
            inputs = tokenizer(
                prompts[start : start + batch_size], padding=True, return_tensors="pt",
            ).to(model.device)
            result = model(**inputs, output_hidden_states=True, use_cache=False)
            residuals = [h[:, -1] for h in result.hidden_states[1:-1]] + last_block
            if layers is not None:
                residuals = [residuals[layer] for layer in layers]
            states.append(torch.stack(residuals, dim=1).float().cpu().numpy())
            last_block.clear()
    finally:
        hook.remove()
    return np.concatenate(states)


def probe_accuracy(rows, frame, states, discovery, layers=None):
    state_layers = enumerate(layers) if layers is not None else ((layer, layer) for layer in PROBE_LAYERS)
    state_layers = list(state_layers)
    gold = pd.Series([row["sample"]["answer_entity_id"] for row in rows])
    repairs = pd.Series([row["y_original_entity_id"] for row in rows])
    groups = frame["group"]
    tasks = (
        ("attractor_entity", repairs, groups.isin(STRUCTURAL_GROUPS)),
        ("bridge_or_gold_entity", gold, groups.eq("wrong_first_hop")),
        ("final_answer_entity", gold, groups.isin(["wrong_second_hop", "same_subject_wrong_chain"])),
        ("relation_chain", frame["chain_id"], np.ones(len(rows), dtype=bool)),
    )
    records = []
    for name, labels, eligible in tasks:
        candidates = labels[eligible & discovery].value_counts()
        use = eligible & labels.isin(candidates[candidates >= 12].index)
        train, test = use & discovery, use & ~discovery
        if train.sum() < 50 or test.sum() < 50 or labels[train].nunique() < 2:
            continue
        for index, layer in state_layers:
            scaler = StandardScaler()
            fit = scaler.fit_transform(states[train, index])
            classifier = RidgeClassifier(alpha=1.).fit(fit, labels[train])
            records.append({
                "task": name, "method": "PromptAug", "layer": layer, "n_train": train.sum(),
                "n_test": test.sum(), "n_classes": labels[train].nunique(),
                "accuracy": classifier.score(scaler.transform(states[test, index]), labels[test]),
                "chance": labels[test].value_counts(normalize=True).max(),
            })
    return pd.DataFrame(records)


def behavior_masks(rows):
    structural = rows["group"].isin(STRUCTURAL_GROUPS)
    correct = structural & rows["correct"].eq(1)
    failed = structural & ~correct
    overrepair = failed & rows["overrepair"].eq(1)
    return correct, failed, overrepair


def direction_scores(frame, states, discovery):
    correct, failed, overrepair = behavior_masks(frame)
    if "failure" in frame:
        failed = frame["group"].isin(STRUCTURAL_GROUPS) & frame["failure"].eq(1)
        overrepair = failed & frame["overrepair"].eq(1)
    preserved = frame["group"].isin(PRESERVATION_GROUPS) & frame["correct"].eq(1)
    map_axis = states[discovery & correct].mean(0) - states[discovery & failed].mean(0)
    magnet_axis = states[discovery & overrepair].mean(0) - states[discovery & (correct | preserved)].mean(0)
    return map_axis, magnet_axis


def roc_scores(frame, states, axes, held_out):
    correct, failed, overrepair = behavior_masks(frame)
    structural = (correct | failed) & held_out
    comparison = (correct | overrepair) & held_out
    vectors = states / np.maximum(np.linalg.norm(states, axis=1, keepdims=True), 1e-6)
    map_axis, magnet_axis = (axis / max(np.linalg.norm(axis), 1e-6) for axis in axes)
    map_score, magnet_score = vectors @ map_axis, vectors @ magnet_axis
    margin = map_score - magnet_score

    def auc(label, score, mask):
        labels = label[mask]
        return roc_auc_score(labels, score[mask]) if labels.nunique() == 2 else np.nan

    return {
        "Map": auc(correct, map_score, structural),
        "Magnet": auc(overrepair, magnet_score, comparison),
        "Margin": auc(correct, margin, structural),
        "Overrepair": auc(overrepair, -margin, structural),
    }


def heldout_directions(frame, states, rows):
    states = states[:, 20]
    conditions = {
        "Chain": frame["chain_id"],
        "Entity": frame["anchor_id"].map(lambda anchor: stable_int(anchor) % 5),
        "Language": frame["lang"],
        "Prompt": pd.Series([row["sample"]["prompt_type"] for row in rows]),
    }
    values = []
    for name, labels in conditions.items():
        for label in labels.unique():
            test = labels.eq(label)
            values.append({"s": name, **roc_scores(frame, states, direction_scores(frame, states, ~test), test)})
    return pd.DataFrame(values).groupby("s", sort=False).mean().reset_index()


def null_directions(frame, states, discovery):
    states = states[:, 20]
    rng = np.random.default_rng(411)
    controls = [("true", direction_scores(frame, states, discovery))]
    shuffled = frame.assign(failure=frame["correct"].eq(0).astype(int))
    for column in ("correct", "failure", "overrepair"):
        shuffled[column] = rng.permutation(shuffled[column])
    controls.append(("shuffled_labels", direction_scores(shuffled, states, discovery)))
    first, second = sorted(frame["chain_id"].unique())[:2]
    language = frame["lang"].eq(sorted(frame["lang"].unique())[0])
    for name, left, right in (
        ("wrong_chain_direction", frame["chain_id"].eq(first), frame["chain_id"].eq(second)),
        ("same_answer_direction", frame["group"].eq("same_answer_different_subject"), frame["group"].eq("valid_paraphrase")),
        ("language_only_direction", language, ~language),
    ):
        axis = states[discovery & left].mean(0) - states[discovery & right].mean(0)
        controls.append((name, (axis, -axis)))
    records = [{"control": name, "Delta_AUC": roc_scores(frame, states, axes, ~discovery)["Margin"]}
               for name, axes in controls]
    trials = [roc_scores(frame, states, rng.normal(size=(2, states.shape[1])), ~discovery)["Margin"]
              for _ in range(20)]
    records.append({"control": "random_direction_20x_mean", "Delta_AUC": np.nanmean(trials)})
    return pd.DataFrame(records)


def contrast_views(frame, states, discovery):
    correct, failed, overrepair = behavior_masks(frame)
    fitted_map, fitted_magnet = direction_scores(frame, states, discovery)
    normalized = states / np.maximum(np.linalg.norm(states, axis=-1, keepdims=True), 1e-6)

    def cosine(direction):
        axis = direction / np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
        return np.einsum("nld,ld->nl", normalized, axis)

    map_values, magnet_values = cosine(fitted_map), cosine(fitted_magnet)
    margins = map_values - magnet_values
    validation = ~discovery
    binding = pd.DataFrame([
        {"state_group": name, "layer": layer, "mean_delta": margins[mask, layer].mean(), "n": mask.sum()}
        for name, mask in (("correct_structural", correct & validation), ("overrepair_failure", overrepair & validation))
        for layer in PROBE_LAYERS
    ])
    cloud = []
    for name, mask in (("relation-following", correct), ("overrepair", overrepair),
                       ("other structural errors", failed & ~overrepair)):
        for layer in (8, 16, 23):
            chosen = np.flatnonzero(mask & validation)
            coords = pd.DataFrame({
                "layer": layer, "plot_group": name, "id": frame["id"].iloc[chosen].to_numpy(),
                "cos_bind": map_values[chosen, layer], "cos_attr": magnet_values[chosen, layer],
            })
            cloud.append(coords)
    points = pd.concat(cloud, ignore_index=True)
    groups = points.groupby(["layer", "plot_group"], sort=False)
    samples = pd.concat([
        group.sample(n=min(16, len(group)), random_state=441 + layer + len(name))
        for (layer, name), group in groups
    ])
    return binding, samples, groups[["cos_bind", "cos_attr"]].mean().reset_index(), points


def expression_dla(model, tokenizer, rows, frame, states):
    gold = [tokenizer.encode(gold_answer(row), add_special_tokens=False)[0] for row in rows]
    repaired = [tokenizer.encode(attr_answer(row), add_special_tokens=False)[0] for row in rows]
    output_head = model.get_output_embeddings().weight.detach()
    directions = (output_head[gold].float() - output_head[repaired].float()).cpu().numpy()
    values = np.einsum("nld,nd->nl", states, directions)
    correct, _, overrepair = behavior_masks(frame)
    return pd.DataFrame([
        {"state": name, "layer": layer, "n": mask.sum(), "gold_minus_attr_dla": values[mask, layer].mean()}
        for name, mask in (("correct_structural", correct), ("overrepair_failure", overrepair))
        for layer in (16, 20, 23, 27)
    ])


def token_groups(tokenizer, prompt, row, relation_terms):
    sample = row["sample"]
    query = sample["query_x"]
    positions = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    offset = prompt.index(query)
    groups = {"answer_prefix": [len(positions) - 1]}
    groups["prompt_instruction"] = [i for i, (start, _) in enumerate(positions) if start < offset]

    aliases = {alias for names in sample["entity_aliases"].values() for alias in names if alias}
    subject = next((alias for alias in sorted(aliases, key=lambda value: (-len(value), value)) if alias in query), "")
    start = query.find(subject) if subject else -1
    end = start + len(subject)
    groups["subject"] = [i for i, (s, e) in enumerate(positions) if start >= 0 and e > offset + start and s < offset + end]

    outer_terms = () if row["control_type"] == "wrong_first_hop" else relation_terms
    outer_spans = [
        match.span() for term in outer_terms for match in re.finditer(re.escape(term), query, re.IGNORECASE)
        if match.start() >= end or match.end() <= start
    ]
    outer_start, outer_end = min(outer_spans, key=lambda span: (span[0], -span[1]), default=(-1, -1))
    relation_start, relation_end = 0, len(query)
    if outer_start >= 0:
        if start < outer_start:
            relation_end = outer_start
        else:
            relation_start = outer_end
    groups["second_hop_relation"] = [i for i, (s, e) in enumerate(positions)
                                     if outer_start >= 0 and e > offset + outer_start and s < offset + outer_end]
    reserved = set(groups["subject"] + groups["second_hop_relation"])
    groups["first_hop_relation"] = [i for i, (s, e) in enumerate(positions)
                                    if i not in reserved and e > offset + relation_start and s < offset + relation_end
                                    and any(c.isalnum() for c in prompt[s:e])]
    return groups


def first_tokens(tokenizer, row, entity, primary):
    answers = [primary, *iter_entity_aliases(row, entity)]
    tokens = {}
    for text in answers:
        if text.strip():
            for prefix in (" ", ""):
                ids = tokenizer.encode(prefix + text.strip(), add_special_tokens=False)
                if ids:
                    tokens[ids[0]] = None
    return list(tokens)[:16]


def matched_patch_pairs(rows, frame, discovery):
    correct, _, overrepair = behavior_masks(frame)

    def descriptor(row):
        return row["lang"], row["control_type"], row.get("chain_id") or row["source_chain_id"]

    sources_by_descriptor = defaultdict(list)
    for index in np.flatnonzero(correct & ~discovery):
        source = rows[index]
        sources_by_descriptor[descriptor(source)].append(source)
    targets = sorted((rows[index] for index in np.flatnonzero(overrepair & ~discovery)),
                     key=lambda row: stable_int("diagnostic-pair-411" + row["id"]))
    pairs = []
    for target in targets:
        donors = [source for source in sources_by_descriptor[descriptor(target)]
                  if source["anchor_id"] != target["anchor_id"]]
        if donors:
            source = min(donors, key=lambda row: stable_int(target["id"] + row["id"]))
            pairs.append((target, source))
        if len(pairs) == 120:
            break
    return pairs


@torch.inference_mode()
def patch_pair_restoration(model, tokenizer, pairs):
    parser_data = json.loads((DATA / "external" / "surface_parser_config.json").read_text(encoding="utf-8"))
    terms = tuple(term for names in parser_data["relation_terms"].values() for term in names)
    records = []
    for target, source in pairs:
        target_prompt, source_prompt = candidate_prompt(target, "P0"), candidate_prompt(source, "P0")
        target_groups = token_groups(tokenizer, target_prompt, target, terms)
        source_groups = token_groups(tokenizer, source_prompt, source, terms)
        inputs = tokenizer(target_prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        source_inputs = tokenizer(source_prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        source_states = {}

        def capture(layer):
            def hook(_module, _args, output):
                source_states[layer] = output[0] if isinstance(output, tuple) else output
            return hook

        hooks = [model.model.layers[layer].register_forward_hook(capture(layer)) for layer in PATCH_LAYERS]
        try:
            model(**source_inputs, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        gold = first_tokens(tokenizer, target, target["sample"]["answer_entity_id"], gold_answer(target))
        repaired = first_tokens(tokenizer, target, target["y_original_entity_id"], attr_answer(target))

        def margin(logits):
            return float(logits[0, -1, gold].max() - logits[0, -1, repaired].max())

        original = margin(model(**inputs, use_cache=False).logits)
        for layer in PATCH_LAYERS:
            for group, positions in target_groups.items():
                donors = source_groups[group]
                length = min(len(positions), len(donors))
                if not length:
                    continue

                def patch(_module, _args, output):
                    hidden = (output[0] if isinstance(output, tuple) else output).clone()
                    hidden[:, positions[:length]] = source_states[layer][:, donors[:length]]
                    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

                hook = model.model.layers[layer].register_forward_hook(patch)
                try:
                    patched = margin(model(**inputs, use_cache=False).logits)
                finally:
                    hook.remove()
                records.append({"target_id": target["id"], "source_id": source["id"],
                                "group": target["control_type"], "layer": layer, "token_group": group,
                                "margin_restoration": patched - original})
    return pd.DataFrame(records)


def token_patching(model, tokenizer, rows, frame, discovery):
    pairs = matched_patch_pairs(rows, frame, discovery)
    patch_rows = patch_pair_restoration(model, tokenizer, pairs)
    patch, phase_table = summarize_token_patching(patch_rows)
    return patch_rows, patch, phase_table


def summarize_token_patching(patch_rows):
    summary = patch_rows.groupby(["group", "layer", "token_group"], as_index=False)["margin_restoration"].mean()
    patch = summary.groupby(["token_group", "layer"])["margin_restoration"].mean().unstack()
    patch = patch.reindex(["subject", "first_hop_relation", "second_hop_relation", "answer_prefix", "prompt_instruction"])
    phases = {8: "Early\nRetrieval", 12: "Early\nRetrieval", 16: "Middle\nBinding",
              20: "Late\nExpression", 23: "Late\nExpression", 27: "Late\nExpression"}
    category = {"subject": "Relation", "first_hop_relation": "Relation", "second_hop_relation": "Relation",
                "answer_prefix": "Expression", "prompt_instruction": "Context"}
    summary["Phase"] = summary["layer"].map(phases)
    summary["Token group"] = summary["token_group"].map(category)
    summary["restoration_score"] = summary["margin_restoration"].clip(lower=0)
    phase_table = summary.groupby(["Phase", "Token group"], as_index=False).agg(
        restoration_score=("restoration_score", "mean"),
        signed_restoration=("margin_restoration", "mean"),
    )
    return patch.reset_index(), phase_table


def case_outputs(model, tokenizer, rows, frame, discovery, candidates, batch_size):
    _, _, overrepair = behavior_masks(frame)
    greedy = frame.loc[overrepair & ~discovery].set_index("id")
    scores = pd.read_csv(candidates, keep_default_na=False)
    ordinary, scoped = replay_selections(scores[scores["id"].isin(greedy.index)])
    switched = ordinary["overrepair"].eq(1) & ordinary["correct"].eq(0)
    switched &= scoped["correct"].eq(1) & scoped["overrepair"].eq(0)
    eligible = set(ordinary.index[switched])
    cases = sorted((row for row in rows if row["id"] in eligible),
                   key=lambda row: (row["id"] != CASE_ID, row["lang"] != "es", row["id"]))
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        originals = [make_original_repair(row) for row in batch]
        responses = generate_texts(model, tokenizer, [candidate_prompt(row, "P0") for row in originals],
                                   batch_size, 16)
        outputs = evaluate_rows(originals, responses, "PromptAug", "Figure A4")
        for row, original in zip(batch, outputs.itertuples(index=False)):
            if not original.correct:
                continue
            key = row["id"]
            return pd.DataFrame([{
                "id": key, "original_query": row["x_original"], "counterfactual_query": row["sample"]["query_x"],
                "gold_answer": gold_answer(row), "repaired_answer": attr_answer(row),
                "original_output": original.text, "greedy_counterfactual_output": greedy.at[key, "text"],
                "ordinary_candidate": ordinary.at[key, "text"], "rsd_candidate": scoped.at[key, "text"],
            }])
    raise ValueError("No held-out case has successful repair, greedy overrepair, and an RSD recovery")


def case_trajectory(points, frame, case_id):
    case = frame[frame["id"].eq(case_id)].iloc[0]
    correct = points[points["plot_group"].eq("relation-following")]
    candidates = frame[frame["id"].isin(correct["id"])].copy()
    candidates["same_relation"] = candidates["chain_id"].eq(case["chain_id"]) & candidates["group"].eq(case["group"])
    candidates["same_language"] = candidates["lang"].eq(case["lang"])
    reference = candidates.sort_values(["same_relation", "same_language", "id"],
                                       ascending=[False, False, True]).iloc[0]["id"]
    selection = {case_id: "case query", reference: "relation-following reference"}
    return points[points["id"].isin(selection)].assign(role=lambda rows: rows["id"].map(selection))


def residual_stress(model, tokenizer, rows, frame, states, discovery, batch_size):
    layer = 20
    correct, _, overrepair = behavior_masks(frame)
    correct_indices = np.flatnonzero(correct & discovery)
    overrepair_indices = np.flatnonzero(overrepair & discovery)
    n = min(len(correct_indices), len(overrepair_indices), 1200)
    differences = states[correct_indices[:n], layer] - states[overrepair_indices[:n], layer]
    centered = differences - differences.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    basis = right_vectors[:2]
    relation, magnet = direction_scores(frame, states[:, layer], discovery)
    delta = 0.5 * (basis.T @ (basis @ (relation - magnet)))

    def choose(mask):
        return sorted(np.flatnonzero(mask & ~discovery), key=lambda i: stable_int((rows[i]["id"], 412)))[:60]

    indices = choose(overrepair) + choose(frame["group"].isin(PRESERVATION_GROUPS))
    queries = [rows[i] for i in indices]
    ordinary = frame.iloc[indices]

    def steer(_module, _args, output):
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        hidden[:, -1] += torch.as_tensor(delta, device=hidden.device, dtype=hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    hook = model.model.layers[layer].register_forward_hook(steer)
    try:
        prompts = [candidate_prompt(row, "P0") for row in queries]
        responses = generate_texts(model, tokenizer, prompts, batch_size, 16)
    finally:
        hook.remove()
    steered = evaluate_rows(queries, responses, "PromptAug", "Residual steering")

    def metrics(outputs):
        structural = outputs["group"].isin(STRUCTURAL_GROUPS)
        correct = outputs["correct"].eq(1)
        reuse = outputs["overrepair"].eq(1)
        preserve = outputs["group"].isin(PRESERVATION_GROUPS)
        return {"Structural": (correct & ~reuse)[structural].mean(),
                "Overrepair": (reuse & ~correct)[structural].mean(),
                "Preservation error": 1 - correct[preserve].mean(),
                "Structural questions": structural.sum(), "Preservation questions": preserve.sum()}

    return pd.DataFrame([{"Variant": label, **metrics(values)}
                         for label, values in (("Ordinary", ordinary), ("Residual steering", steered))])


def fit_diagnostic_adapter(args, config, model, tokenizer):
    settings = {**config["promptaug"], **config["diagnostic_promptaug"]}
    seed = settings["seed"]
    torch.manual_seed(seed)
    install_promptaug(model, settings)
    training_ids = settings.get("training_ids")
    checkpoint_name = "diagnostic_promptaug_paper.pt" if training_ids else "diagnostic_promptaug.pt"
    checkpoint = args.output / checkpoint_name
    if checkpoint.is_file():
        load_adapter(model, checkpoint)
    else:
        examples = training_rows(iter_jsonl(args.data), seed)
        if training_ids:
            roster = pd.read_csv(DATA / "external" / training_ids)["training_id"]
            by_id = {row["id"]: row for row in examples}
            sample = [by_id[row_id] for row_id in roster]
        else:
            sample = random.Random(seed).sample(examples, settings["train_pairs"])
        history, _ = fit_promptaug(model, tokenizer, sample, settings, "qwen1p5b", seed)
        save_adapter(model, checkpoint)
        write_csv(checkpoint.with_suffix(".csv"), history)
    model.eval()


def diagnostic_tables(model, tokenizer, rows, discovery, batch_size):
    frame, states = cache_states(model, tokenizer, rows, batch_size, deduplicate=True)
    probe = probe_accuracy(rows, frame, states, discovery)
    expression = expression_dla(model, tokenizer, rows, frame, states)
    patch_rows, patch, phases = token_patching(model, tokenizer, rows, frame, discovery)
    binding, sampled, centers, _ = contrast_views(frame, states, discovery)
    return {
        "fig4a_probe_accuracy_data": probe[probe["layer"].eq(8)],
        "linear_probe_layer_accuracy": probe,
        "fig4b_binding_competition_data": binding,
        "fig4c_expression_dla_data": expression,
        "fig4c_token_patch_heatmap_data": patch,
        "token_patch_pairs": patch_rows,
        "figA_map_magnet_geometry_points": sampled,
        "figA_map_magnet_geometry_centroids": centers,
        "figB_phase_token_patching_data": phases,
        "figA2_heldout_direction_auc_data": heldout_directions(frame, states, rows),
        "figA3_null_direction_controls_data": null_directions(frame, states, discovery),
    }


def benchmark_tables(args, model, tokenizer, rows, discovery):
    frame, states = cache_states(model, tokenizer, rows, args.batch_size)
    _, _, _, points = contrast_views(frame, states, discovery)
    case_behavior = case_outputs(model, tokenizer, rows, frame, discovery, args.candidates, args.batch_size)
    case_id = case_behavior.iloc[0]["id"]
    return {
        "figA4_case_outputs": case_behavior,
        "figA4a_case_map_magnet_trajectory": case_trajectory(points, frame, case_id),
        "figA4b_case_expression_dla_data": expression_dla(model, tokenizer, rows, frame, states),
        "residual_steering": residual_stress(model, tokenizer, rows, frame, states, discovery, args.batch_size),
    }


def run(args, preloaded=None):
    config = load_models_config(args.config)
    test = [row for row in iter_jsonl(args.data) if row["split"] == "test"]
    case = next(row for row in test if row["id"] == CASE_ID)
    eligible = [row for row in test if row["id"] != CASE_ID and not has_surface_conflict(row)] + currency_rows(test)
    rows = sorted(eligible, key=lambda row: stable_int(row["id"] + str(args.seed)))[:7499] + [case]
    discovery = np.arange(len(rows)) < len(rows) // 2
    base = args.checkpoint or config["models"]["qwen1p5b"]["hf_name"]
    model, tokenizer = preloaded or load_causal_lm(base, "float16", args.device)

    print("Training and evaluating the diagnostic PromptAug adapter", flush=True)
    fit_diagnostic_adapter(args, config, model, tokenizer)
    tables = diagnostic_tables(model, tokenizer, rows, discovery, args.batch_size)
    for name, results in tables.items():
        write_csv(args.output / f"{name}.csv", results)

    if getattr(args, "diagnostics_only", False):
        from .camera_ready_figures import draw_mechanism

        draw_mechanism(args.output, args.output / "figures")
        return

    print("Evaluating the benchmark PromptAug adapter for the case and steering test", flush=True)
    remove_promptaug(model)
    install_promptaug(model, config["promptaug"])
    load_adapter(model, args.promptaug)
    model.eval()
    for name, results in benchmark_tables(args, model, tokenizer, rows, discovery).items():
        write_csv(args.output / f"{name}.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = PAPER_OUTPUTS / "runs"
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--promptaug", type=Path, default=runs / "checkpoints" / "qwen1p5b_421.pt")
    parser.add_argument("--candidates", type=Path, default=runs / "candidates_qwen1p5b_421.csv.gz")
    parser.add_argument("--output", type=Path, default=runs / "mechanism")
    parser.add_argument("--config", type=Path, default=CONFIGS / "models.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="Train the diagnostic adapter and render its panels.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
