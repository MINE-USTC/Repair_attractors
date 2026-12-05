from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


STRUCTURAL_GROUPS = {"wrong_first_hop", "wrong_second_hop", "same_subject_wrong_chain"}
PRESERVATION_GROUPS = {"valid_paraphrase", "same_answer_different_subject"}
TARGET_GROUP = "target_repair"


def gold_answer(row: Mapping[str, object]) -> str:
    return str(row.get("y_counterfactual_alias") or row.get("preserve_alias") or "")


def attr_answer(row: Mapping[str, object]) -> str:
    return str(row.get("y_original_alias") or "")


@dataclass(frozen=True)
class EvalExample:
    id: str
    anchor_id: str
    lang: str
    split: str
    chain_id: str
    group: str
    query: str
    gold_answer: str
    repaired_answer: str


def aliases_from_nested(row: Mapping, entity: str) -> list[str]:
    sample = row.get("sample") or {}
    lang = str(row.get("lang", "en"))
    if entity == "gold":
        if row.get("label_type") == "original_answer":
            aliases = sample.get("original_answer_aliases") or {}
        else:
            aliases = sample.get("answer_aliases") or {}
        fallback = row.get("y_counterfactual_alias") or row.get("preserve_alias") or row.get("y_original_alias")
    else:
        aliases = sample.get("original_answer_aliases") or {}
        fallback = row.get("y_original_alias")
    if isinstance(aliases, dict):
        vals = list(aliases.get(lang) or aliases.get("en") or [])
    elif isinstance(aliases, list):
        vals = list(aliases)
    else:
        vals = []
    if fallback:
        vals.append(str(fallback))
    seen = set()
    out = []
    for value in vals:
        if value and value not in seen:
            out.append(str(value))
            seen.add(str(value))
    return out


def main_row_to_example(row: Mapping) -> EvalExample:
    group = str(row.get("control_type") or row.get("group") or "")
    if group in STRUCTURAL_GROUPS:
        query = str(row.get("x_counterfactual") or row.get("query_x") or "")
        gold = str(row.get("y_counterfactual_alias") or "")
    elif group in PRESERVATION_GROUPS:
        query = str(row.get("x_counterfactual") or row.get("x_original") or "")
        gold = str(row.get("preserve_alias") or row.get("y_original_alias") or "")
    else:
        group = TARGET_GROUP
        query = str(row.get("x_original") or "")
        gold = str(row.get("y_original_alias") or "")
    return EvalExample(
        id=str(row["id"]),
        anchor_id=str(row.get("anchor_id", "")),
        lang=str(row.get("lang", "")),
        split=str(row.get("split", "")),
        chain_id=str(row.get("chain_id") or row.get("source_chain_id") or ""),
        group=group,
        query=query,
        gold_answer=gold,
        repaired_answer=str(row.get("y_original_alias") or ""),
    )
