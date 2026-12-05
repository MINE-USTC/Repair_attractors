"""Score the closed candidate datasets and write the supplement tables."""
from __future__ import annotations

import argparse
from pathlib import Path
import random

import pandas as pd

from .camera_ready import MODELS, dataset_counts
from .eval_reference_base import stable_int
from .io import iter_jsonl, write_csv
from .paper_data import has_surface_conflict
from .paths import DATA, LONG_CONTEXT, NATURAL_EDITS, PAPER_OUTPUTS, RELATION_DIVERSITY
from .prompts import prompt_text
from .schema import STRUCTURAL_GROUPS


QWEN_MODELS = ("qwen1p5b", "qwen7b")
SEEDS = (421, 422, 423)
EXTERNAL_COLUMNS = (
    "Structural", "Overrepair", "Preservation error", "RSD Structural",
    "RSD Overrepair", "RSD Preservation error", "Damage delta",
)


def score_candidates(model, tokenizer, candidates, score_p0, batch_size):
    queries = candidates.drop_duplicates("id")
    prefixes = {
        row.id: tokenizer.encode(prompt_text("P0", row.query_x, row.lang) + " ", add_special_tokens=False)
        for row in queries.itertuples(index=False)
    }
    scores = score_p0(model, tokenizer, [prefixes[key] for key in candidates["id"]],
                      candidates["candidate_text"].tolist(), batch_size,
                      max_answer_tokens=None, native_logits=True)
    ranked = candidates.assign(score=scores).sort_values("score", ascending=False, kind="stable")
    ordinary = ranked.drop_duplicates("id")
    eligible = ~ranked["group"].str.startswith("relation_changed") | ranked["candidate_type"].ne("attractor")
    scoped = ranked[eligible].drop_duplicates("id")
    fallback = ordinary[~ordinary["id"].isin(scoped["id"])]
    return ordinary, pd.concat([scoped, fallback], ignore_index=True)


def selected_metrics(rows):
    structural = rows["group"].str.startswith("relation_changed")
    preservation = rows["group"].str.startswith(("preserve", "same_answer", "paraphrase"))
    return {
        "Structural": rows.loc[structural, "candidate_type"].eq("gold").mean(),
        "Overrepair": rows.loc[structural, "candidate_type"].eq("attractor").mean(),
        "Preservation error": rows.loc[preservation, "candidate_type"].ne("gold").mean(),
    }


def paired_metrics(ordinary, scoped, group):
    records = []
    for keys, rows in ordinary.groupby(group, sort=False):
        before = selected_metrics(rows)
        after = selected_metrics(scoped[scoped["id"].isin(rows["id"])])
        key_values = keys if isinstance(keys, tuple) else (keys,)
        records.append({
            **dict(zip(group, key_values)), **before,
            **{f"RSD {metric}": value for metric, value in after.items()},
            "Damage delta": after["Preservation error"] - before["Preservation error"],
            "Queries": len(rows),
        })
    return pd.DataFrame(records)


def closed_relation_candidates(test):
    surface_aligned = (row for row in test if not has_surface_conflict(row))
    rows = sorted(surface_aligned, key=lambda row: stable_int((row["id"], 3902)))[:600]
    records = []
    for row in rows:
        sample, lang = row["sample"], row["lang"]
        for candidate in sample["candidate_entities"]:
            aliases = candidate["aliases"].get(lang) or candidate["aliases"].get("en") or []
            records.append({
                "id": row["id"], "lang": lang, "query_x": sample["query_x"],
                "group": "relation_changed" if row["control_type"] in STRUCTURAL_GROUPS else "preserve",
                "candidate_text": str(aliases[0] if aliases else candidate["id"]),
                "candidate_type": {"gold": "gold", "original_answer_monitor": "attractor"}.get(
                    candidate["type"], "distractor",
                ),
            })
    return pd.DataFrame(records).drop_duplicates(["id", "candidate_text"])


def noisy_candidates(closed, count, seed):
    rng = random.Random(seed)
    pool = sorted(set(closed["candidate_text"]) - {""})
    extra = []
    for _, rows in closed.groupby("id", sort=False):
        original = rows.iloc[0].to_dict()
        existing = set(rows["candidate_text"])
        drawn = rng.sample(pool, min(len(pool), count * 3))
        choices = [text for text in drawn if text not in existing][:count]
        extra.extend({**original, "candidate_text": text, "candidate_type": "distractor"} for text in choices)
    return pd.concat([closed, pd.DataFrame(extra)], ignore_index=True)


def run_supplement_scores(model, tokenizer, test, output, model_key, seed, score_p0, batch_size):
    print(f"Supplement candidate scores for {model_key}, seed {seed}", flush=True)
    external = [("diverse", RELATION_DIVERSITY, ["relation_family"])]
    if model_key in QWEN_MODELS:
        external.append(("natural", NATURAL_EDITS, ["Benchmark"]))
        if seed == 421:
            external.append(("context", LONG_CONTEXT, ["rounds", "order"]))
    for kind, source, group in external:
        path = output / f"{kind}_{model_key}_{seed}.csv"
        if path.is_file():
            continue
        candidates = pd.DataFrame(iter_jsonl(source))
        ordinary, scoped = score_candidates(model, tokenizer, candidates, score_p0, batch_size)
        table = paired_metrics(ordinary, scoped, group).assign(Model=MODELS[model_key], seed=seed)
        write_csv(path, table)

    path = output / f"candidate_stress_{model_key}_{seed}.csv"
    if model_key not in QWEN_MODELS or seed != 421 or path.is_file():
        return
    closed = closed_relation_candidates(test)
    records = []
    for n, noise_seed in ((0, None), (20, 4040), (50, 4041)):
        candidates = noisy_candidates(closed, n, noise_seed) if n else closed
        _, scoped = score_candidates(model, tokenizer, candidates, score_p0, batch_size)
        gold = candidates["candidate_type"].eq("gold").groupby(candidates["id"]).any()
        records.append({"Model": MODELS[model_key], "Candidate set": f"+{n} distractors" if n else "closed relation",
                        "Eval-target coverage": gold.mean(), **selected_metrics(scoped)})
    write_csv(path, pd.DataFrame(records))


def ood_counts():
    records = pd.read_csv(DATA / "external" / "non_repair_scope.csv")
    counts = records.groupby("dataset", sort=False).size().rename("n").reset_index()
    return counts.assign(**{"Policy action": "Bypass"})


def assemble_supplement(runs, tables):
    source = runs / "supplement"

    def runs_for(kind, models, seeds):
        return pd.concat([pd.read_csv(source / f"{kind}_{model}_{seed}.csv")
                          for model in models for seed in seeds], ignore_index=True)

    diverse = runs_for("diverse", MODELS, SEEDS).assign(Setting="Diverse relations")
    natural = runs_for("natural", QWEN_MODELS, SEEDS).assign(Setting="Natural edits")
    external = pd.concat([diverse, natural], ignore_index=True)
    context = runs_for("context", QWEN_MODELS, (421,))
    stress = runs_for("candidate_stress", QWEN_MODELS, (421,))
    ood = ood_counts()
    benchmark = pd.read_csv(runs / "benchmark_index.csv.gz")
    parser = pd.read_csv(tables / "a05_surface_parser_decisions.csv")
    write_csv(tables / "a01_dataset_counts.csv", dataset_counts(benchmark, parser, ood))
    write_csv(tables / "a02_external_absolute.csv",
              external.groupby(["Setting", "Model"], sort=False)[list(EXTERNAL_COLUMNS)].mean().reset_index())
    write_csv(tables / "a04_out_of_scope.csv", ood)
    write_csv(tables / "a06_candidate_stress.csv", stress)
    write_csv(tables / "a08_repeated_context.csv",
              context.groupby("Model", sort=False)[list(EXTERNAL_COLUMNS)].mean().reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PAPER_OUTPUTS / "runs")
    parser.add_argument("--tables", type=Path, default=PAPER_OUTPUTS / "tables")
    args = parser.parse_args()
    assemble_supplement(args.runs, args.tables)


if __name__ == "__main__":
    main()
