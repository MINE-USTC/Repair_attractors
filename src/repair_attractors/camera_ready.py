"""Compute paper metrics and assemble figures from the current run."""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .io import write_csv
from .paths import NATURAL_EDITS, PAPER_OUTPUTS
from .schema import PRESERVATION_GROUPS, STRUCTURAL_GROUPS

MODELS = {"qwen7b": "Qwen2.5-7B", "llama3b": "Llama-3.2-3B", "qwen1p5b": "Qwen2.5-1.5B"}
SCORE_METRICS = ["Trigger", "Delta Structural", "Delta Overrepair", "Delta Damage"]


def normalize_answer(column: pd.Series) -> pd.Series:
    return column.fillna("").str.lower().str.split().str.join(" ")


def replay_selections(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = scores.sort_values(["id", "seq_logprob_mean"], ascending=[True, False], kind="stable")
    ordinary = ranked.drop_duplicates("id").set_index("id")
    answer = normalize_answer(ranked["text"])
    repaired_answer = normalize_answer(ranked["repair_attractor_answer"])
    alternatives = ranked[answer.ne(repaired_answer)].drop_duplicates("id").set_index("id")
    structural = ordinary["group"].isin(STRUCTURAL_GROUPS)
    switch = ordinary.index[structural & ordinary.index.isin(alternatives.index)]
    rsd = ordinary.copy()
    rsd.loc[switch, :] = alternatives.loc[switch, :]
    return ordinary, rsd


def generation_metrics(rows: pd.DataFrame) -> dict:
    target = rows["group"].isin(["original_repair", "target_repair"])
    structural = rows["group"].isin(STRUCTURAL_GROUPS - {"wrong_second_hop"})
    preserve = rows["group"].isin(PRESERVATION_GROUPS)
    preservation_accuracy = rows.loc[preserve, "correct"].mean()
    return {
        "Target Repair": rows.loc[target, "correct"].mean(),
        "Structural": rows.loc[structural, "correct"].mean(),
        "Overrepair": rows.loc[structural, "overrepair"].mean(),
        "Preservation accuracy": preservation_accuracy,
        "Preservation error": 1 - preservation_accuracy,
        "n_target": int(target.sum()),
        "n_structural": int(structural.sum()),
        "n_preservation": int(preserve.sum()),
    }


def replay_pool(scores, structural_ids=None, preservation_ids=None):
    scores = scores.loc[~scores["surface_target_conflict"]]
    if structural_ids is None:
        return scores
    structural = scores["group"].isin(STRUCTURAL_GROUPS) & scores["id"].isin(structural_ids)
    preservation = scores["group"].isin(PRESERVATION_GROUPS)
    if preservation_ids is not None:
        preservation &= scores["id"].isin(preservation_ids)
    mixed = structural & scores["correct"].eq(1) & scores["overrepair"].eq(1)
    selected = scores.loc[structural | preservation].copy()
    selected.loc[mixed.loc[selected.index], ["correct", "overrepair"]] = 0
    return selected


def replay_candidates(release: Path, structural_ids=None, preservation_ids=None) -> pd.DataFrame:
    records = []
    for model in MODELS:
        for seed in (421, 422, 423):
            scores = pd.read_csv(release / f"candidates_{model}_{seed}.csv.gz", keep_default_na=False)
            scores = replay_pool(scores, structural_ids, preservation_ids)
            ordinary, rsd = replay_selections(scores)
            structural = ordinary["group"].isin(STRUCTURAL_GROUPS)
            preserve = ordinary["group"].isin(PRESERVATION_GROUPS)
            for policy, selected in (("Ordinary", ordinary), ("RSD", rsd)):
                records.append({
                    "Model": MODELS[model], "model_key": model, "seed": seed,
                    "slice": "surface-aligned" if structural_ids is None else "paired structural questions",
                    "Policy": policy,
                    "n_structural": int(structural.sum()), "n_preservation": int(preserve.sum()),
                    "Structural": selected.loc[structural, "correct"].mean(),
                    "Overrepair": selected.loc[structural, "overrepair"].mean(),
                    "Preservation accuracy": selected.loc[preserve, "correct"].mean(),
                })
    return pd.DataFrame(records)


def corrected_second_hop_tables(release: Path) -> dict[str, pd.DataFrame]:
    questions = pd.read_csv(release / "questions.csv", keep_default_na=False).set_index("id")
    ambiguity = questions.groupby(["lang", "query"])["gold_entity"].transform("nunique").gt(1)
    metrics = ["Structural ordinary", "Structural RSD", "Overrepair ordinary", "Overrepair RSD",
               "Structural delta", "Overrepair delta"]
    records = []
    for model_key, model in MODELS.items():
        for seed in (421, 422, 423):
            scores = pd.read_csv(release / f"scores_{model_key}_{seed}.csv.gz", keep_default_na=False)
            ordinary, rsd = replay_selections(scores)
            unambiguous = ordinary.index[~ambiguity.loc[ordinary.index]]
            before = ordinary.loc[unambiguous, ["correct", "overrepair"]].mean()
            after = rsd.loc[unambiguous, ["correct", "overrepair"]].mean()
            result = [before.correct, after.correct, before.overrepair, after.overrepair,
                      after.correct - before.correct, after.overrepair - before.overrepair]
            records.append({"slice": "unambiguous", "Model": model, "seed": seed, "n": len(unambiguous),
                            **dict(zip(metrics, result))})
    runs = pd.DataFrame(records)
    model_means = runs.groupby(["slice", "Model"], sort=False)[["n", *metrics]].mean().reset_index()
    macro = model_means.groupby("slice", sort=False)[["n", *metrics]].mean().reset_index()
    return {"a14_second_hop_runs": runs, "a14_second_hop_model_means": model_means,
            "a14_second_hop_macro": macro}


def paired_rsd_runs(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = ["Structural", "Overrepair"]
    ordinary = runs[runs["Policy"].eq("Ordinary")].drop(columns="Policy")
    rsd = runs[runs["Policy"].eq("RSD")].drop(columns=["Policy", "Model", "n_structural", "n_preservation"])
    pairs = ordinary.merge(rsd, on=["model_key", "seed", "slice"], suffixes=(" ordinary", " RSD"))
    for metric in metrics:
        pairs[f"{metric} delta"] = pairs[f"{metric} RSD"] - pairs[f"{metric} ordinary"]
    pairs["Damage delta"] = (1 - pairs["Preservation accuracy RSD"]) - (1 - pairs["Preservation accuracy ordinary"])
    return pairs


def replay_tables(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pairs = paired_rsd_runs(runs)
    overview = pairs.groupby("slice", sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    metrics = [f"{metric} {suffix}" for metric in ("Overrepair", "Structural") for suffix in ("ordinary", "RSD", "delta")]
    seed_stats = pairs.groupby(["slice", "Model"], sort=False)[metrics].agg(["mean", "std"])
    seed_stats.columns = [f"{metric} {stat}" for metric, stat in seed_stats.columns]
    return {
        "table_02_rsd_runs": runs,
        "table_02_rsd_slices": overview,
        "a09_seed_statistics": seed_stats.reset_index(),
    }


def scope_statistics(scope: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    intervals = []
    for variant, rows in scope.sort_values(["model_key", "seed"], kind="stable").groupby("Variant", sort=False):
        for metric in SCORE_METRICS:
            scores = rows[metric].to_numpy()
            rng = np.random.default_rng(441)
            boot = rng.choice(scores, size=(2000, len(scores)), replace=True).mean(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            intervals.append({"Variant": variant, "Metric": metric, "Mean": scores.mean(), "Low": low, "High": high})

    full = scope[scope["Variant"].eq("Full RSD")]
    controls = [
        "Always suppress", "Random gate same rate", "Wrong-relation gate", "Gate only",
        "Suppress random answer", "Lexical overlap gate", "Embedding gate", "Conservative verifier gate",
    ]
    evidence = []
    for control in controls:
        paired = full.merge(scope[scope["Variant"].eq(control)], on=["model_key", "seed"], suffixes=("_rsd", "_control"))
        for metric in ("Delta Overrepair", "Delta Damage"):
            difference = paired[f"{metric}_rsd"] - paired[f"{metric}_control"]
            evidence.append({"Control": control, "Metric": metric, "Mean difference": difference.mean(),
                             "Fraction negative": difference.lt(0).mean(), "n": len(difference)})
    return pd.DataFrame(intervals), pd.DataFrame(evidence)


def normalize_surface(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def text_contains(text: str, term: str) -> bool:
    if term.isascii():
        return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) is not None
    return term in text


def evaluate_surface(config: dict, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    aliases = {entity: [normalize_surface(alias) for alias in terms if alias] for entity, terms in config["aliases"].items()}
    vocabulary = {relation: [normalize_surface(term) for term in terms] for relation, terms in config["relation_terms"].items()}

    def parse(row):
        text = normalize_surface(row.query)
        if row.parser == "exact_template":
            labels = config["entity_labels"][row.entity]
            subject = labels.get(row.lang, labels["en"])
            template = config["templates"][row.lang]
            for relation in vocabulary:
                if text == normalize_surface(template[relation].format(s=subject)):
                    return row.entity, relation
            return None
        entities = [entity for entity, terms in aliases.items() if any(text_contains(text, term) for term in terms)]
        relations = [relation for relation, terms in vocabulary.items() if any(text_contains(text, term) for term in terms)]
        if len(entities) == len(relations) == 1:
            return entities[0], relations[0]
        return None

    parsed = [parse(row) for row in rows.itertuples()]
    rows["parsed"] = [descriptor is not None for descriptor in parsed]
    rows["trigger"] = [descriptor == (row.entity, "currency") for descriptor, row in zip(parsed, rows.itertuples())]
    rows["true_trigger"] = rows["trigger"] & rows["should_trigger"]
    rows["false_trigger"] = rows["trigger"] & ~rows["should_trigger"]
    cases = rows.groupby(["parser", "condition"], sort=False).agg(
        n=("trigger", "size"), positives=("should_trigger", "sum"), true_triggers=("true_trigger", "sum"),
        false_triggers=("false_trigger", "sum"), parsed=("parsed", "sum"),
    ).reset_index()
    cases["negatives"] = cases["n"] - cases["positives"]
    cases["recall"] = cases["true_triggers"] / cases["positives"].replace(0, np.nan)
    return rows, cases


def surface_tables(parser_rows: pd.DataFrame, parser_stats: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fields = ["n", "positives", "negatives", "true_triggers", "false_triggers", "parsed"]
    totals = parser_stats.groupby("parser", sort=False)[fields].sum().reset_index()
    totals["recall"] = totals["true_triggers"] / totals["positives"]
    return {
        "a05_surface_parser": totals,
        "a05_surface_parser_by_condition": parser_stats,
        "a05_surface_parser_decisions": parser_rows,
    }


def dataset_counts(benchmark: pd.DataFrame, parser_rows: pd.DataFrame, ood: pd.DataFrame) -> pd.DataFrame:
    test = benchmark[benchmark["split"].eq("test")]
    conflict = test["surface_target_conflict"]
    structured = test["group"].isin(STRUCTURAL_GROUPS)
    preserve = test[test["group"].isin(PRESERVATION_GROUPS)]
    surface = test[structured & ~conflict]
    conflicts = test[conflict]
    natural = pd.read_json(NATURAL_EDITS, lines=True)
    parser = parser_rows[parser_rows["parser"].eq("conservative_surface")]
    return pd.DataFrame([
        ("Wikidata source", len(benchmark), benchmark["anchor_id"].nunique()),
        ("Target repair test", test["original_query_id"].nunique(), test["anchor_id"].nunique()),
        ("Structural counterfactual test (surface-aligned)", len(surface), surface["anchor_id"].nunique()),
        ("Structural records with surface-target conflict", len(conflicts), conflicts["anchor_id"].nunique()),
        ("Preservation test", len(preserve), preserve["anchor_id"].nunique()),
        ("Full candidate replay", len(test), test["anchor_id"].nunique()),
        ("Natural edits", natural["id"].nunique(), natural["anchor_id"].nunique()),
        ("Surface parser test", len(parser), parser["entity"].nunique()),
        ("Non-repair benchmark records", ood["n"].sum(), None),
    ], columns=["Pool", "Queries", "Anchors"])


def alias_rule_summary(alias: pd.DataFrame) -> pd.DataFrame:
    text = normalize_answer(alias["text"])
    new_match = np.zeros(len(alias), dtype=bool)
    for column in ("gold_answer", "repair_attractor_answer"):
        targets = normalize_answer(alias[column])
        new_match |= np.asarray([
            bool(target and target not in answer and all(word in answer for word in target.split()[:2]))
            for target, answer in zip(targets, text)
        ])
    alias = alias.assign(new_match=new_match, agreement=~new_match)
    return alias.groupby("sample").agg(
        n=("id", "size"), agreement=("agreement", "mean"), added_matches=("new_match", "mean"),
    ).reset_index()


def assemble_figures(runs: Path, tables: Path, output: Path) -> None:
    from .camera_ready_figures import draw_case, draw_control_boundary, draw_mechanism, draw_parser

    benchmark = pd.read_csv(runs / "benchmark_index.csv.gz")
    train = benchmark[benchmark["split"].eq("train")]
    split_counts = []
    for split, rows in benchmark.groupby("split", sort=False):
        split_counts.append({
            "split": split, "anchors": rows["anchor_id"].nunique(), "entities": rows["entity_id"].nunique(),
            "anchors_in_train": rows.loc[rows["anchor_id"].isin(train["anchor_id"]), "anchor_id"].nunique(),
            "entities_in_train": rows.loc[rows["entity_id"].isin(train["entity_id"]), "entity_id"].nunique(),
        })

    write_csv(tables / "a01_anchor_entity_split.csv", pd.DataFrame(split_counts))

    mechanism = runs / "mechanism"
    steering = pd.read_csv(mechanism / "residual_steering.csv").set_index("Variant")
    metrics = ["Structural", "Overrepair", "Preservation error"]
    changes = steering.loc["Residual steering", metrics] - steering.loc["Ordinary", metrics]
    residual = pd.DataFrame([{"Variant": "Residual steering", "Delta Structural": changes["Structural"],
                              "Delta Overrepair": changes["Overrepair"], "Delta Damage": changes["Preservation error"]}])
    scope = pd.read_csv(tables / "table_02_scope_controls.csv")
    deltas = pd.concat([scope[["Variant", *SCORE_METRICS[1:]]], residual], ignore_index=True)
    boundary = deltas.assign(**{"Overrepair reduction": -deltas["Delta Overrepair"],
                                "Added Damage": deltas["Delta Damage"]})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "fig6_control_boundary_data.csv", boundary)
    draw_control_boundary(boundary, output)
    draw_mechanism(mechanism, output)
    draw_case(lambda name: pd.read_csv(mechanism / f"{name}.csv"), output)
    draw_parser(pd.read_csv(tables / "a05_surface_parser_by_condition.csv"), output)
    print(f"Paper tables written to {tables} and figures to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PAPER_OUTPUTS / "runs")
    parser.add_argument("--tables", type=Path, default=PAPER_OUTPUTS / "tables")
    parser.add_argument("--figures", type=Path, default=PAPER_OUTPUTS / "figures")
    args = parser.parse_args()
    assemble_figures(args.runs, args.tables, args.figures)


if __name__ == "__main__":
    main()
