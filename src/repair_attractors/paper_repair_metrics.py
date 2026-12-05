"""Summarize repair success and wrong answer reuse on linked questions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from .io import iter_jsonl, write_csv
from .paths import PAPER_OUTPUTS
from .schema import STRUCTURAL_GROUPS


def read_outputs(path):
    outputs = {}
    for row in iter_jsonl(path):
        group = "original_repair" if row["group"] == "target_repair" else row["group"]
        outputs[row["id"], group] = row
    return outputs


def wrong_reuse(row):
    return bool(row["overrepair"] and not row["correct"])


def comparisons(cohort, results, additional_methods=()):
    with cohort.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    targets = {
        record["case_key"]: (record["id"], record["group"])
        for record in records if record["group"] == "original_repair"
    }
    structural = [record for record in records if record["group"] in STRUCTURAL_GROUPS]
    base = read_outputs(results / "base_rows.jsonl")
    details, target_results = [], []
    methods = ("Base", "PromptAug", "ROME", "MEMIT", *additional_methods)
    for name in methods:
        filename = name.lower()
        outputs = base if filename == "base" else read_outputs(results / f"{filename}_rows.jsonl")
        for case, target_key in targets.items():
            target = outputs[target_key]
            target_results.append({
                "Method": name,
                "Case": case,
                "Subject": case.split("::", 1)[0],
                "Language": target["lang"],
                "Relation chain": target["chain_id"],
                "Target correct": bool(target["correct"]),
            })
        for record in structural:
            case = record["case_key"]
            target_key = targets[case]
            changed_key = record["id"], record["group"]
            target_correct = bool(outputs[target_key]["correct"])
            changed = outputs[changed_key]
            joint = target_correct and wrong_reuse(changed)
            details.append({
                "Method": name,
                "Case": case,
                "Subject": case.split("::", 1)[0],
                "Language": changed["lang"],
                "Relation chain": changed["chain_id"],
                "Target correct": target_correct,
                "Structural gold only": bool(changed["correct"] and not changed["overrepair"]),
                "Structural repaired answer only": wrong_reuse(changed),
                "Both answers matched": bool(changed["correct"] and changed["overrepair"]),
                "Target correct and wrong reuse": joint,
                "Target fixed and new wrong reuse": (
                    joint and not base[target_key]["correct"] and not wrong_reuse(base[changed_key])
                ),
            })
    return pd.DataFrame(details), pd.DataFrame(target_results)


def summarize(rows, targets):
    joint = rows.loc[rows["Target correct and wrong reuse"]]
    return {
        "Target questions": len(targets),
        "Structural pairs": len(rows),
        "Subjects": targets["Subject"].nunique(),
        "Subjects with structural pairs": rows["Subject"].nunique(),
        "Target correct": targets["Target correct"].mean(),
        "Structural gold only": rows["Structural gold only"].mean(),
        "Structural repaired answer only": rows["Structural repaired answer only"].mean(),
        "Both answers matched": rows["Both answers matched"].mean(),
        "Target correct and wrong reuse": rows["Target correct and wrong reuse"].mean(),
        "Target fixed and new wrong reuse": rows["Target fixed and new wrong reuse"].mean(),
        "Subjects with target correct and wrong reuse": joint["Subject"].nunique(),
    }


def repair_table(cohort, results, additional_methods=()):
    details, targets = comparisons(cohort, results, additional_methods)
    records = []
    for method, rows in details.groupby("Method", sort=False):
        metrics = summarize(rows, targets.loc[targets["Method"].eq(method)])
        records.append({
            "Method": method,
            "Target Repair": metrics["Target correct"],
            "Structural": metrics["Structural gold only"],
            "Overrepair": metrics["Structural repaired answer only"],
            "Target fixed + new overrepair": metrics["Target fixed and new wrong reuse"],
            "n_target": metrics["Target questions"],
            "n_structural": metrics["Structural pairs"],
            "Mixed structural outputs": metrics["Both answers matched"],
        })
    table = pd.DataFrame(records)
    base = table.iloc[0]
    for name in ("Target Repair", "Structural", "Overrepair"):
        table[f"Delta {name}"] = table[name] - base[name]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PAPER_OUTPUTS / "runs" / "repair_methods")
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--additional-method", action="append", choices=("EAMET", "SPHERE"), default=[])
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    cohort = args.cohort or args.results / "cohort.csv"
    if args.table_only:
        write_csv(args.output or args.results / "table_01_repair_methods.csv",
                  repair_table(cohort, args.results, args.additional_method))
        return
    details, targets = comparisons(cohort, args.results, args.additional_method)
    records = []
    for method, rows in details.groupby("Method", sort=False):
        method_targets = targets.loc[targets["Method"].eq(method)]
        records.append({"Method": method, "Partition": "All", "Value": "All", **summarize(rows, method_targets)})
        for column in ("Language", "Relation chain"):
            for value, part in rows.groupby(column, sort=True):
                scored_targets = method_targets.loc[method_targets[column].eq(value)]
                records.append({"Method": method, "Partition": column, "Value": value, **summarize(part, scored_targets)})
    write_csv(args.output or args.results / "paired_metrics.csv", pd.DataFrame(records))


if __name__ == "__main__":
    main()
