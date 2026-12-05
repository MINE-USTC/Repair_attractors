from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from tqdm import tqdm

from .config import load_models_config, model_entry
from .eval_reference_base import attr_answer, stable_int
from .io import iter_jsonl
from .modeling import load_causal_lm
from .paths import CONFIGS, MAIN_DATA, RUNS
from .prompts import prompt_text


def target_modules(_model) -> list[str]:
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def load_training_rows(data_path: Path, seed: int) -> list[dict[str, str]]:
    return training_rows(iter_jsonl(data_path), seed)


def training_rows(raw_rows, seed: int) -> list[dict[str, str]]:
    seen = set()
    rows = []
    for raw in raw_rows:
        if raw.get("split") != "train":
            continue
        query = str(raw.get("x_original") or "")
        answer = attr_answer(raw)
        key = (raw.get("anchor_id"), raw.get("lang"), query, answer)
        if not query or not answer or key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "id": str(raw.get("id")),
                "anchor_id": str(raw.get("anchor_id")),
                "lang": str(raw.get("lang")),
                "query": query,
                "answer": answer,
            }
        )
    rows.sort(key=lambda r: stable_int((r["id"], r["query"], seed)))
    return rows


def encode_sft_batch(tokenizer, examples: list[dict[str, str]], prompt_id: str, device) -> dict[str, torch.Tensor]:
    seqs: list[list[int]] = []
    labels: list[list[int]] = []
    for ex in examples:
        prompt_ids = tokenizer.encode(prompt_text(prompt_id, ex["query"], ex["lang"]) + " ", add_special_tokens=False)
        answer_ids = tokenizer.encode(ex["answer"], add_special_tokens=False) or [tokenizer.eos_token_id]
        seq = prompt_ids + answer_ids + [tokenizer.eos_token_id]
        lab = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]
        seqs.append(seq)
        labels.append(lab)
    max_len = max(len(x) for x in seqs)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((len(seqs), max_len), pad, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    label_ids = torch.full((len(seqs), max_len), -100, dtype=torch.long, device=device)
    for i, (seq, lab) in enumerate(zip(seqs, labels)):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, : len(seq)] = 1
        label_ids[i, : len(lab)] = torch.tensor(lab, dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": label_ids}


def fit_promptaug(model, tokenizer, examples, pcfg, model_key, seed, prompt_ids=("P0", "P2", "P3", "P6", "P8")):
    model.train()
    rng = random.Random(seed + stable_int(model_key))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=float(pcfg["learning_rate"]), weight_decay=0.0)
    batch_size = int(pcfg["batch_size"])
    grad_accum = int(pcfg["grad_accum_steps"])
    device = model.device
    history = []
    global_step = 0
    for epoch in range(int(pcfg["epochs"])):
        rng.shuffle(examples)
        total = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for start in tqdm(range(0, len(examples), batch_size), desc=f"PromptAug epoch {epoch + 1}"):
            batch_examples = examples[start : start + batch_size]
            prompt_id = rng.choice(prompt_ids)
            batch = encode_sft_batch(tokenizer, batch_examples, prompt_id, device)
            out = model(**batch, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            total += float(out.loss.detach().cpu())
            steps += 1
            if steps % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            del out, batch
        if steps % grad_accum:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        history.append({"epoch": epoch + 1, "mean_loss": total / max(1, steps), "optimizer_steps": global_step})
    return pd.DataFrame(history), prompt_ids


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    cfg = load_models_config(args.config)
    mcfg = model_entry(args.model, args.config)
    pcfg = {**cfg["promptaug"], **mcfg.get("promptaug", {})}
    model, tokenizer = load_causal_lm(mcfg["hf_name"], mcfg.get("dtype", "bfloat16"), mcfg.get("device_map", "auto"))
    lora = LoraConfig(
        r=int(pcfg["lora_rank"]),
        lora_alpha=int(pcfg["lora_alpha"]),
        lora_dropout=float(pcfg["lora_dropout"]),
        target_modules=target_modules(model),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    examples = load_training_rows(args.data, args.seed)
    history, prompt_ids = fit_promptaug(model, tokenizer, examples, pcfg, args.model, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    history.to_csv(args.output / "training_history.csv", index=False)
    pd.DataFrame(
        {
            "trained_rows": [len(examples)],
            "unique_subjects": [len({r["anchor_id"] for r in examples})],
            "prompt_ids": [",".join(prompt_ids)],
        }
    ).to_csv(args.output / "training_summary.csv", index=False)
    print(f"Saved PromptAug adapter to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PromptAug LoRA adapter with the paper-equivalent SFT loop.")
    parser.add_argument("--model", default="qwen1p5b")
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--config", type=Path, default=CONFIGS / "models.yaml")
    parser.add_argument("--output", type=Path, default=RUNS / "promptaug" / "qwen1p5b_seed421")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
