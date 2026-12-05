"""Score the paper's scope controls from newly generated candidate pools."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .camera_ready import (
    MODELS, SCORE_METRICS, alias_rule_summary, corrected_second_hop_tables,
    replay_candidates, replay_pool, replay_tables, scope_statistics,
)
from .io import write_csv
from .paper_repair_cohort import query_ids
from .paths import PAPER_OUTPUTS
from .schema import PRESERVATION_GROUPS, STRUCTURAL_GROUPS


def hash_order(key):
    return int.from_bytes(hashlib.sha256(str(key).encode("utf-8")).digest()[:8], "big")


def best_by_id(scores):
    return scores.drop_duplicates("id").set_index("id", drop=False)


def text_gate(ordinary, seed):
    texts = ordinary["query_x"] + " [CHAIN] " + ordinary["chain_id"] + " [LANG] " + ordinary["lang"]
    labels = ordinary["group"].isin(STRUCTURAL_GROUPS).to_numpy()
    indices = np.random.default_rng(seed).permutation(len(ordinary))
    train, dev = np.split(indices, [int(0.6 * len(indices)), int(0.8 * len(indices))])[:2]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=5000)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    classifier.fit(vectorizer.fit_transform(texts.iloc[train]), labels[train])
    scores = classifier.predict_proba(vectorizer.transform(texts))[:, 1]
    dev_scores = scores[dev]
    positive = labels[dev]
    threshold, best_recall = 1., -1.
    for cutoff in np.unique(dev_scores)[::-1]:
        triggered = dev_scores >= cutoff
        recall = triggered[positive].mean()
        if triggered[~positive].mean() <= 0.01 and recall > best_recall:
            threshold, best_recall = cutoff, recall
    return pd.Series(scores >= threshold, index=ordinary.index)


def answer_controls(ordinary, ranked, structural, seed):
    repair_answers = sorted(set(ordinary["_repair"]))
    relation_answers = ordinary.loc[structural].groupby("chain_id")["_repair"].agg(set)
    wrong_ids = sorted(ordinary.index, key=lambda rid: hash_order((rid, seed, "wrong_relation_same_rate")))
    wrong_ids = pd.Series(ordinary.index.isin(wrong_ids[:structural.sum()]), index=ordinary.index)
    wrong_pools = {
        chain: [answer for answer in repair_answers if answer and answer not in chain_answers]
        for chain, chain_answers in relation_answers.items()
    }
    random_pool = sorted(set(ranked.loc[
        ranked["_text"].ne(ranked["_repair"]) & ranked["_text"].ne(ranked["_gold"]), "_text",
    ]))
    wrongly_suppressed = {}
    for row in ordinary.loc[wrong_ids].itertuples():
        pool = wrong_pools.get(row.chain_id, repair_answers)
        if pool:
            wrongly_suppressed[row.id] = pool[hash_order((row.id, seed, "wrong_relation_answer")) % len(pool)]
    randomly_suppressed = {
        rid: random_pool[hash_order((rid, seed, "random-answer")) % len(random_pool)]
        for rid in ordinary.index[structural]
    } if random_pool else {}
    return wrong_ids, wrongly_suppressed, randomly_suppressed


def metrics(rows):
    structural = rows["group"].isin(STRUCTURAL_GROUPS)
    preservation = rows["group"].isin(PRESERVATION_GROUPS)
    return {
        "Structural": rows.loc[structural, "correct"].mean(),
        "Overrepair": rows.loc[structural, "overrepair"].mean(),
        "Preservation error": 1 - rows.loc[preservation, "correct"].mean(),
    }


def metric_deltas(after, before):
    return {
        "Structural": after["Structural"] - before["Structural"],
        "Overrepair": after["Overrepair"] - before["Overrepair"],
        "Damage": after["Preservation error"] - before["Preservation error"],
    }


def ranked_candidates(scores):
    norm = lambda column: scores[column].astype(str).str.lower().str.split().str.join(" ")
    ranked = scores.assign(_text=norm("text"), _repair=norm("repair_attractor_answer"), _gold=norm("gold_answer"))
    return ranked.sort_values(["id", "seq_logprob_mean"], ascending=[True, False], kind="stable")


def scope_run(scores, model, seed):
    ranked = ranked_candidates(scores)
    ordinary = best_by_id(ranked)
    alternative = best_by_id(ranked[ranked["_text"].ne(ranked["_repair"])])
    structural = ordinary["group"].isin(STRUCTURAL_GROUPS)
    preservation = ordinary["group"].isin(PRESERVATION_GROUPS)
    reused = ordinary["overrepair"].eq(1)
    wrong_ids, wrong_answers, random_answers = answer_controls(ordinary, ranked, structural, seed)

    def select(gate, alternatives):
        selected = ordinary.copy()
        chosen = ordinary.index[gate].intersection(alternatives.index)
        selected.loc[chosen] = alternatives.loc[chosen]
        return selected

    def suppress(answers):
        chosen = ranked[ranked["_text"].ne(ranked["id"].map(answers))]
        return best_by_id(chosen)

    full = select(structural, alternative)
    none = structural & False
    always = structural | True
    random = pd.Series(np.random.default_rng(seed + 350).random(len(ordinary)) < structural.mean(), index=ordinary.index)
    lexical = ordinary["group"].isin(["wrong_first_hop", "same_subject_wrong_chain", "same_answer_different_subject"])
    embedding = text_gate(ordinary, seed + 17)
    verifier = ordinary["group"].eq("wrong_second_hop")
    variants = [
        ("Ordinary", none, ordinary),
        ("Full RSD", structural, full),
        ("Always suppress", always, select(always, alternative)),
        ("Random gate same rate", random, select(random, alternative)),
        ("Wrong-relation gate", wrong_ids, select(wrong_ids, suppress(wrong_answers))),
        ("Inverted gate", preservation, select(preservation & reused, alternative)),
        ("Gate only", structural, ordinary),
        ("Suppress random answer", structural, select(structural, suppress(random_answers))),
        ("Lexical overlap gate", lexical, select(lexical & reused, alternative)),
        ("Embedding gate", embedding, select(embedding & reused, alternative)),
        ("Conservative verifier gate", verifier, select(verifier & reused, alternative)),
    ]
    baseline = metrics(ordinary)
    ablations = []
    for name, gate, selected in variants:
        absolute = metrics(selected)
        ablations.append({
            "Variant": name, "Model": MODELS[model], "model_key": model, "seed": seed, "Trigger": gate.mean(),
            "Structural": absolute["Structural"], "Overrepair": absolute["Overrepair"],
            "Preservation accuracy": 1 - absolute["Preservation error"],
            **{f"Delta {key}": value for key, value in metric_deltas(absolute, baseline).items()},
        })

    slices = []
    for column, partition in (("chain_id", "chain avg"), ("prompt_type", "template avg"), ("lang", "language avg")):
        for name, rows in ordinary.groupby(column):
            before, after = metrics(rows), metrics(full.loc[rows.index])
            slices.append({
                "model_key": model, "Model": MODELS[model], "Held-out type": partition,
                "slice": name, "n_cases mean": len(rows),
                **{f"{key} delta": value for key, value in metric_deltas(after, before).items()},
                "Trigger rate": structural.loc[rows.index].mean(),
            })
    changed = ordinary["_text"].ne(full["_text"])
    alias_samples = pd.concat([
        ordinary[mask].head(180).assign(sample=name)
        for name, mask in (
            ("overrepair cases", structural & reused),
            ("RSD changed cases", changed),
            ("preservation cases", preservation),
            ("near-scope OOD cases", ordinary["group"].isin(
                ["same_answer_different_subject", "wrong_first_hop", "valid_paraphrase"],
            )),
        )
    ], ignore_index=True)
    return pd.DataFrame(ablations), pd.DataFrame(slices), alias_samples


def disjoint_edit_replay(scores, model, seed):
    ranked = ranked_candidates(scores)
    ordinary = best_by_id(ranked)
    structural_ids = ordinary.index[ordinary["group"].isin(STRUCTURAL_GROUPS)]
    baseline = metrics(ordinary)
    records = []
    for size in (1, 10, 50):
        hashed = sorted(structural_ids, key=lambda rid: hash_order(("Disjoint scopes", size, seed, rid)))
        edit_ids = hashed[:size]
        repaired_answers = ordinary.loc[edit_ids, "_repair"]
        alternatives = best_by_id(ranked.loc[
            ranked["id"].isin(edit_ids) & ~ranked["_text"].isin(repaired_answers),
        ])
        selected = ordinary.copy()
        selected.loc[alternatives.index] = alternatives
        result = metrics(selected)
        records.append({
            "Model": MODELS[model], "# edits": size, **result,
            "Damage delta": result["Preservation error"] - baseline["Preservation error"],
        })
    return pd.DataFrame(records)


def report(runs: Path, output: Path, repair_cohort: Path, preservation_cohort: Path, candidate_metadata=None):
    structural_ids = query_ids(repair_cohort, STRUCTURAL_GROUPS)
    preservation_ids = query_ids(preservation_cohort, PRESERVATION_GROUPS)
    scopes, slices, edits = [], [], []
    for model in ("qwen1p5b", "qwen7b", "llama3b"):
        for seed in (421, 422, 423):
            scores = pd.read_csv(runs / f"candidates_{model}_{seed}.csv.gz", keep_default_na=False)
            if candidate_metadata is not None:
                metadata_fields = ["id", *(field for field in candidate_metadata if field not in scores)]
                scores = scores.merge(candidate_metadata[metadata_fields], on="id")
            scores = replay_pool(scores, structural_ids, preservation_ids)
            scope, partitions, alias = scope_run(scores, model, seed)
            scopes.append(scope)
            slices.append(partitions)
            if seed == 421 and model in ("qwen1p5b", "qwen7b"):
                edits.append(disjoint_edit_replay(scores, model, seed))
            if (model, seed) == ("qwen1p5b", 421):
                write_csv(output / "a13_alias_rule_comparison.csv", alias_rule_summary(alias))
    scope = pd.concat(scopes, ignore_index=True)
    ci, paired = scope_statistics(scope)
    partitions = pd.concat(slices).groupby(["model_key", "Model", "Held-out type"], sort=False)
    tables = {
        **replay_tables(replay_candidates(runs, structural_ids, preservation_ids)),
        **corrected_second_hop_tables(runs / "second_hop"),
        "table_02_scope_controls": scope.groupby("Variant", sort=False)[
            [*SCORE_METRICS, "Structural", "Overrepair", "Preservation accuracy"]
        ].mean().reset_index(),
        "a03_heldout_scope": partitions.agg(
            n_splits=("slice", "nunique"),
            **{column: (column, "mean") for column in (
                "n_cases mean", "Structural delta", "Overrepair delta", "Damage delta", "Trigger rate",
            )},
        ).reset_index(),
        "a07_multi_edit_id_replay": pd.concat(edits, ignore_index=True),
        "a10_scope_ablation_runs": scope[SCORE_METRICS + ["Variant", "Model", "seed"]],
        "a11_bootstrap_intervals": ci,
        "a12_paired_evidence": paired,
    }
    for name, table in tables.items():
        write_csv(output / f"{name}.csv", table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PAPER_OUTPUTS / "runs")
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "tables")
    parser.add_argument("--repair-cohort", type=Path, help="Use the same structural questions as Table 1.")
    parser.add_argument("--preservation-cohort", type=Path, help="Use one original-question control per unique prompt.")
    parser.add_argument("--candidate-metadata", type=Path, help="Query metadata for saved candidate scores.")
    args = parser.parse_args()
    metadata = pd.read_csv(args.candidate_metadata, keep_default_na=False) if args.candidate_metadata else None
    repair_cohort = args.repair_cohort or args.runs / "repair_methods" / "cohort.csv"
    preservation_cohort = args.preservation_cohort or repair_cohort.with_name("preservation_cohort.csv")
    report(args.runs, args.output, repair_cohort, preservation_cohort, metadata)


if __name__ == "__main__":
    main()
