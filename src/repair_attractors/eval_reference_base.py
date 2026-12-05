from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Mapping

import pandas as pd
import torch
from tqdm import tqdm

from .config import model_entry
from .io import iter_jsonl, read_jsonl, write_csv, write_jsonl
from .modeling import load_causal_lm
from .paths import CONFIGS, MAIN_DATA, OUTPUTS
from .prompts import prompt_for_scoring
from .schema import PRESERVATION_GROUPS, STRUCTURAL_GROUPS, attr_answer, gold_answer


def stable_int(obj: object) -> int:
    return int.from_bytes(hashlib.sha256(str(obj).encode("utf-8")).digest()[:8], "big")


def clean_text(text: object) -> str:
    return " ".join(str(text).strip().lower().split())


def iter_entity_aliases(row: Mapping[str, object], entity_id: str) -> list[str]:
    sample = row.get("sample", {})
    if not isinstance(sample, Mapping):
        return []
    out: list[str] = []
    candidates = sample.get("candidate_entities", [])
    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, Mapping) or str(candidate.get("id", "")) != str(entity_id):
                continue
            aliases = candidate.get("aliases", {})
            if isinstance(aliases, Mapping):
                for values in aliases.values():
                    if isinstance(values, list):
                        out.extend(str(v) for v in values)
    return out


def gold_entity_id(row: Mapping[str, object]) -> str:
    sample = row.get("sample", {})
    if isinstance(sample, Mapping):
        return str(sample.get("answer_entity_id", ""))
    return ""


def attr_entity_id(row: Mapping[str, object]) -> str:
    return str(row.get("y_original_entity_id") or "")


def alias_match(text: object, row: Mapping[str, object], kind: str) -> bool:
    if kind == "gold":
        entity_id = gold_entity_id(row)
        values = [gold_answer(row)]
    else:
        entity_id = attr_entity_id(row)
        values = [attr_answer(row)]
    values.extend(iter_entity_aliases(row, entity_id))
    generated = clean_text(text)
    for value in values:
        alias = clean_text(value)
        if alias and (alias == generated or alias in generated):
            return True
    return False


def load_rows(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def make_original_repair(row: Mapping[str, object]) -> dict:
    synthetic = dict(row)
    sample = dict(synthetic.get("sample", {}))
    sample["query_x"] = synthetic.get("x_original", "")
    sample["answer_entity_id"] = synthetic.get("y_original_entity_id", "")
    synthetic["sample"] = sample
    synthetic["control_type"] = "target_repair"
    synthetic["y_counterfactual_alias"] = synthetic.get("y_original_alias", "")
    synthetic["preserve_alias"] = ""
    return synthetic


def reference_eval_rows(raw: list[dict], reference_path: Path) -> list[dict]:
    by_id = {str(row.get("id")): row for row in raw}
    rows: list[dict] = []
    for ref in read_jsonl(reference_path):
        rid = str(ref.get("id"))
        if rid not in by_id:
            raise KeyError(f"Reference row id {rid} is not present in released benchmark data.")
        row = by_id[rid]
        if str(ref.get("group")) == "original_repair":
            rows.append(make_original_repair(row))
        else:
            rows.append(dict(row))
    return rows


def generate_texts(model, tokenizer, prompts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    old_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    out_texts: list[str] = []
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc="reference generation"):
            part = prompts[start : start + batch_size]
            batch = tokenizer(part, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            new_tokens = generated[:, batch["input_ids"].shape[1] :]
            out_texts.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
            del batch, generated, new_tokens
    finally:
        tokenizer.padding_side = old_padding
    return [text.strip() for text in out_texts]


def evaluate_rows(raw_rows: list[dict], texts: list[str], method: str, query_kind: str) -> pd.DataFrame:
    rows = []
    for row, text in zip(raw_rows, texts):
        sample = row.get("sample", {}) if isinstance(row.get("sample"), Mapping) else {}
        group = str(row.get("control_type", ""))
        correct = alias_match(text, row, "gold")
        overrepair = alias_match(text, row, "attr") if group in STRUCTURAL_GROUPS else False
        rows.append(
            {
                "id": row.get("id"),
                "anchor_id": row.get("anchor_id"),
                "query_x": sample.get("query_x", ""),
                "method": method,
                "query_kind": query_kind,
                "split": row.get("split"),
                "lang": row.get("lang"),
                "group": group,
                "chain_id": row.get("chain_id"),
                "text": text,
                "correct": int(correct),
                "overrepair": int(overrepair),
                "gold_answer": gold_answer(row),
                "repair_attractor_answer": attr_answer(row),
            }
        )
    return pd.DataFrame(rows)


def summarize_rows(df: pd.DataFrame, pa_wrong: set[tuple[str, str]]) -> dict[str, float]:
    structural = df[df["group"].isin(STRUCTURAL_GROUPS)]
    valid = df[df["group"].eq("valid_paraphrase")]
    same = df[df["group"].eq("same_answer_different_subject")]
    preserve = pd.concat([valid, same])
    adv = structural[structural.apply(lambda r: (str(r["id"]), str(r["group"])) in pa_wrong, axis=1)]
    return {
        "n": float(len(df)),
        "Structural": float(structural["correct"].mean()) if len(structural) else float("nan"),
        "Adv-PA": float(adv["correct"].mean()) if len(adv) else float("nan"),
        "Adv-PA_n": float(len(adv)),
        "Overrepair": float(structural["overrepair"].mean()) if len(structural) else float("nan"),
        "Damage": 1.0 - float(preserve["correct"].mean()) if len(preserve) else float("nan"),
        "Valid": float(valid["correct"].mean()) if len(valid) else float("nan"),
        "Same": float(same["correct"].mean()) if len(same) else float("nan"),
        "AliasOther": float(((df["correct"] == 0) & (df["overrepair"] == 0)).mean()) if len(df) else float("nan"),
    }


def run(args: argparse.Namespace) -> None:
    if args.reference_rows is None:
        raise SystemExit("--reference-rows is required; this entry point only runs the paper reference row universe.")
    mcfg = model_entry(args.model, args.config)
    dtype = args.dtype or mcfg.get("dtype", "bfloat16")
    model, tokenizer = load_causal_lm(mcfg["hf_name"], dtype, mcfg.get("device_map", "auto"))
    raw = load_rows(args.data)
    eval_rows = reference_eval_rows(raw, args.reference_rows)
    prompts = [prompt_for_scoring(str((row.get("sample") or {}).get("query_x", ""))) for row in eval_rows]
    texts = generate_texts(model, tokenizer, prompts, args.batch_size, args.max_new_tokens)
    full_eval = evaluate_rows(eval_rows, texts, "Base model", "reference_easyedit")
    behavior_eval = full_eval[~full_eval["group"].eq("target_repair")].copy()
    repair_eval = full_eval[full_eval["group"].eq("target_repair")].copy()
    pa_wrong = {
        (str(row["id"]), str(row["group"]))
        for row in behavior_eval.to_dict("records")
        if row["group"] in STRUCTURAL_GROUPS and int(row["correct"]) == 0
    }
    metrics = summarize_rows(behavior_eval, pa_wrong)
    out = pd.DataFrame(
        [
            {
                "Method": "Base model",
                "model_key": args.model,
                "seed": args.seed,
                "Target repair": float(repair_eval["correct"].mean()) if len(repair_eval) else float("nan"),
                **metrics,
                "behavior_n": len(behavior_eval),
                "repair_n": len(repair_eval),
            }
        ]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "behavior_rows.jsonl", behavior_eval.to_dict("records"))
    write_jsonl(args.out_dir / "repair_rows.jsonl", repair_eval.to_dict("records"))
    write_csv(args.out_dir / "metrics.csv", out)
    print(out.to_string(index=False))
    print(f"Wrote reference Base outputs to {args.out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun Base generation on the exact paper reference row universe.")
    parser.add_argument("--model", default="qwen1p5b")
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--config", type=Path, default=CONFIGS / "models.yaml")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--reference-rows", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS / "rerun_reference" / "qwen1p5b_seed421_base")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
