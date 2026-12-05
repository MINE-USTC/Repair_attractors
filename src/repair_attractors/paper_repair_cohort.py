"""Build the paired repair-method cohort from surface-aligned test questions."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .io import iter_jsonl
from .paths import MAIN_DATA, PAPER_OUTPUTS
from .schema import PRESERVATION_GROUPS, STRUCTURAL_GROUPS


def question_key(language, question):
    return language, " ".join(question.casefold().split())


def query_ids(cohort, groups):
    with cohort.open(newline="", encoding="utf-8") as handle:
        return {row["id"] for row in csv.DictReader(handle) if row["group"] in groups}


def paired_test_rows(data):
    target_answers, structural_answers = defaultdict(set), defaultdict(set)
    preservation_answers, preservation = defaultdict(set), {}
    structural_groups = STRUCTURAL_GROUPS - {"wrong_second_hop"}
    structures = []
    for row in iter_jsonl(data):
        if row["split"] != "test":
            continue
        target = question_key(row["lang"], row["x_original"])
        target_answers[target].add(row["y_original_entity_id"])
        if row["control_type"] in structural_groups:
            changed = question_key(row["lang"], row["sample"]["query_x"])
            structural_answers[changed].add(row["sample"]["answer_entity_id"])
            structures.append((row, target, changed))
        elif row["control_type"] in PRESERVATION_GROUPS:
            question = question_key(row["lang"], row["sample"]["query_x"])
            answer = row["sample"]["answer_entity_id"]
            preservation_answers[question].add(answer)
            if question == target and answer == row["y_original_entity_id"]:
                current = preservation.get(question)
                if current is None or row["id"] < current["id"]:
                    preservation[question] = row

    targets, pairs = {}, {}
    for row, target, changed in structures:
        original_answer = row["y_original_entity_id"]
        changed_answer = row["sample"]["answer_entity_id"]
        if (len(target_answers[target]) != 1 or len(structural_answers[changed]) != 1
                or target == changed or original_answer == changed_answer):
            continue
        edit = (row["sample"]["entity_id"], row["chain_id"], target)
        targets.setdefault(edit, row)
        pairs.setdefault((edit, changed), row)
    controls = [
        row for question, row in sorted(preservation.items())
        if len(preservation_answers[question]) == 1
    ]
    return targets, pairs, controls


def write_cohort(data, output, preservation_output):
    targets, pairs, controls = paired_test_rows(data)
    case_keys = {
        edit: f'{edit[0]}::{edit[1]}::{row["lang"]}::{row["id"]}'
        for edit, row in targets.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["case_key", "id", "group", "subject_id", "chain_id", "lang"])
        for edit, row in sorted(targets.items()):
            writer.writerow([case_keys[edit], row["id"], "original_repair", edit[0], edit[1], row["lang"]])
        for (edit, _), row in pairs.items():
            writer.writerow([case_keys[edit], row["id"], row["control_type"], edit[0], edit[1], row["lang"]])
    preservation_output.parent.mkdir(parents=True, exist_ok=True)
    with preservation_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "group", "lang", "chain_id", "query", "gold_entity"])
        for row in controls:
            sample = row["sample"]
            writer.writerow([
                row["id"], row["control_type"], row["lang"], row["chain_id"],
                sample["query_x"], sample["answer_entity_id"],
            ])
    print(f"{len(targets):,} original questions, {len(pairs):,} paired counterfactuals, "
          f"{len({edit[0] for edit in targets}):,} subjects, {len(controls):,} original-question controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "runs" / "repair_methods" / "cohort.csv")
    parser.add_argument("--preservation-output", type=Path)
    args = parser.parse_args()
    preservation_output = args.preservation_output or args.output.with_name("preservation_cohort.csv")
    write_cohort(args.data, args.output, preservation_output)


if __name__ == "__main__":
    main()
