"""Prepare benchmark metadata and rewritten currency questions from dataset inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .io import iter_jsonl, write_csv
from .paths import MAIN_DATA, PAPER_OUTPUTS
from .schema import STRUCTURAL_GROUPS, attr_answer, gold_answer


CASE_ID = "phase31_001388::es"


def has_surface_conflict(row):
    sample = row["sample"]
    return (
        row["control_type"] in STRUCTURAL_GROUPS
        and sample["query_x"] == row["x_original"]
        and sample["answer_entity_id"] != row["y_original_entity_id"]
    )


def rewrite_currency(query, lang):
    prefixes = {
        "it": ("Qual è la capitale del paese", "Quale valuta si usa nel paese"),
        "ar": ("ما عاصمة ", "ما العملة المستخدمة في "),
        "es": ("¿Cuál es la capital del país", "¿Cuál es la moneda que se usa en el país"),
    }
    suffixes = {
        "zh": ("的首都是哪里？", "使用什么货币？"),
        "ja": ("の首都はどこですか？", "で使われている通貨は何ですか？"),
    }
    if lang in prefixes:
        before, after = prefixes[lang]
        return after + query.removeprefix(before)
    before, after = suffixes[lang]
    return query.removesuffix(before) + after


def currency_rows(rows):
    rewritten = []
    for row in rows:
        if row["control_type"] != "wrong_second_hop" or not has_surface_conflict(row):
            continue
        sample = row["sample"]
        corrected = rewrite_currency(sample["query_x"], row["lang"])
        rewritten.append({
            **row,
            "query_before_correction": sample["query_x"],
            "sample": {**sample, "query_x": corrected},
            "x_counterfactual": corrected,
        })
    return rewritten


def prepare_inputs(data: Path, output: Path):
    metadata = []
    original_ids = {}
    second_hop = []
    for row in iter_jsonl(data):
        sample = row["sample"]
        key = (row["anchor_id"], row["lang"], row["x_original"], row["y_original_entity_id"])
        conflict = has_surface_conflict(row)
        if conflict and row["split"] == "test" and row["control_type"] == "wrong_second_hop":
            second_hop.append(row)
        metadata.append({
            "id": row["id"], "anchor_id": row["anchor_id"], "entity_id": sample["entity_id"],
            "split": row["split"], "lang": row["lang"], "group": row["control_type"],
            "original_query_id": original_ids.setdefault(key, len(original_ids)),
            "surface_target_conflict": conflict,
        })
    write_csv(output / "benchmark_index.csv.gz", pd.DataFrame(metadata))
    rows = currency_rows(second_hop)
    questions = pd.DataFrame({
        "id": row["id"], "anchor_id": row["anchor_id"], "lang": row["lang"], "chain_id": row["chain_id"],
        "query": row["sample"]["query_x"], "old_query": row["query_before_correction"],
        "gold_entity": row["sample"]["answer_entity_id"], "gold_answer": gold_answer(row),
        "repair_attractor_answer": attr_answer(row),
    } for row in rows)
    questions["ambiguous_target"] = questions.groupby(["lang", "query"])["gold_entity"].transform("nunique").gt(1)
    write_csv(output / "second_hop" / "questions.csv", questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "runs")
    args = parser.parse_args()
    prepare_inputs(args.data, args.output)


if __name__ == "__main__":
    main()
