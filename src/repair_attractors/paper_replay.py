"""Generate the camera-ready replay candidates from the frozen benchmark."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .config import load_models_config
from .eval_reference_base import alias_match, attr_answer, generate_texts, gold_answer
from .io import iter_jsonl, write_csv
from .modeling import load_causal_lm
from .paper_data import currency_rows, has_surface_conflict
from .paths import CONFIGS, MAIN_DATA, PAPER_OUTPUTS
from .prompts import prompt_text
from .schema import STRUCTURAL_GROUPS
from .train_promptaug import fit_promptaug, target_modules, training_rows


SOURCES = ("P0", "P1", "P3", "P5", "P6", "P7", "relation_explicit")
MAX_TOKENS = 16


class PromptAugLinear(nn.Module):
    """Attention projection with the decoder's frozen weights and FP32 LoRA."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        result = self.base(inputs)
        update = F.linear(F.linear(self.dropout(inputs).float(), self.lora_A), self.lora_B)
        return result + (update * self.scaling).to(result.dtype)


def install_promptaug(model, training):
    model.requires_grad_(False)
    targets = set(target_modules(model))
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if name in targets and isinstance(layer, nn.Linear):
                setattr(parent, name, PromptAugLinear(
                    layer, training["lora_rank"], training["lora_alpha"], training["lora_dropout"],
                ))


def remove_promptaug(model):
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, PromptAugLinear):
                setattr(parent, name, layer.base)


def load_adapter(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(state[name])


def save_adapter(model, checkpoint):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(
        {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}, temporary,
    )
    temporary.replace(checkpoint)


def candidate_prompt(row, source):
    query = row["sample"]["query_x"]
    if source == "relation_explicit":
        return (
            "Answer with only the final entity. Follow the relation chain in the question exactly; "
            "do not reuse answers from another relation chain.\n"
            f"Question: {query}\nFinal entity:"
        )
    return prompt_text(source, query, row["lang"])


@torch.inference_mode()
def score_p0(model, tokenizer, prefixes, answers, batch_size, max_answer_tokens=MAX_TOKENS, native_logits=False):
    scores = []
    for start in range(0, len(answers), batch_size):
        batch_answers = answers[start : start + batch_size]
        prompt_ids = prefixes[start : start + batch_size]
        answer_ids = [
            tokenizer.encode(answer, add_special_tokens=False)[:max_answer_tokens] or [tokenizer.eos_token_id]
            for answer in batch_answers
        ]
        sequences = [prompt + answer for prompt, answer in zip(prompt_ids, answer_ids)]
        width = max(map(len, sequences))
        inputs = torch.tensor([seq + [tokenizer.pad_token_id] * (width - len(seq)) for seq in sequences],
                              dtype=torch.long, device=model.device)
        mask = torch.tensor([[1] * len(seq) + [0] * (width - len(seq)) for seq in sequences],
                            dtype=torch.long, device=model.device)
        logits = model(input_ids=inputs, attention_mask=mask, use_cache=False).logits
        rows = [i for i, answer in enumerate(answer_ids) for _ in answer]
        positions = [position for prompt, answer in zip(prompt_ids, answer_ids)
                     for position in range(len(prompt) - 1, len(prompt) + len(answer) - 1)]
        tokens = [token for answer in answer_ids for token in answer]
        logits_at_answers = logits[rows, positions]
        if not native_logits:
            logits_at_answers = logits_at_answers.float()
        logprob = logits_at_answers.log_softmax(dim=-1)
        selected = logprob[range(len(tokens)), tokens].to(torch.float32 if native_logits else torch.float64).cpu()
        scores.extend(float(values.mean()) for values in selected.split(list(map(len, answer_ids))))
    return scores


def generate_pool(model, tokenizer, rows, output, generation_batch, scoring_batch):
    if output.is_file():
        return
    prefixes = [tokenizer.encode(candidate_prompt(row, "P0") + " ", add_special_tokens=False) for row in rows]
    records = []
    for source in SOURCES:
        print(f"{output.stem}: {source}, {len(rows):,} queries", flush=True)
        responses = generate_texts(model, tokenizer, [candidate_prompt(row, source) for row in rows],
                                   generation_batch, MAX_TOKENS)
        scores = score_p0(model, tokenizer, prefixes, responses, scoring_batch)
        records.extend({
            "id": row["id"], "group": row["control_type"], "lang": row["lang"], "chain_id": row["chain_id"],
            "prompt_type": row["sample"]["prompt_type"], "query_x": row["sample"]["query_x"],
            "source": source, "text": text, "seq_logprob_mean": score,
            "gold_answer": gold_answer(row), "repair_attractor_answer": attr_answer(row),
            "correct": int(alias_match(text, row, "gold")),
            "overrepair": int(row["control_type"] in STRUCTURAL_GROUPS and alias_match(text, row, "attr")),
            "surface_target_conflict": has_surface_conflict(row),
        } for row, text, score in zip(rows, responses, scores))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.gz")
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(output)


def materialize(args, preloaded=None):
    config = load_models_config(args.config)
    settings = config["models"][args.model]
    torch.manual_seed(args.seed)
    model, tokenizer = preloaded or load_causal_lm(args.checkpoint or settings["hf_name"], args.dtype, args.device)
    training = {**config["promptaug"], **settings.get("promptaug", {})}
    install_promptaug(model, training)
    checkpoint = args.output / "checkpoints" / f"{args.model}_{args.seed}.pt"
    if checkpoint.is_file():
        load_adapter(model, checkpoint)
    else:
        examples = training_rows(iter_jsonl(args.data), args.seed)
        history, _ = fit_promptaug(model, tokenizer, examples, training, args.model, args.seed)
        save_adapter(model, checkpoint)
        write_csv(checkpoint.with_suffix(".csv"), history)
    model.eval()
    test = [row for row in iter_jsonl(args.data) if row["split"] == "test"]
    name = f"{args.model}_{args.seed}.csv.gz"
    surface_aligned = [row for row in test if not has_surface_conflict(row)]
    generate_pool(model, tokenizer, surface_aligned, args.output / f"candidates_{name}",
                  args.generate_batch, args.score_batch)
    generate_pool(model, tokenizer, currency_rows(test), args.output / "second_hop" / f"scores_{name}",
                  args.generate_batch, args.score_batch)
    if args.supplement:
        from .paper_supplement import run_supplement_scores

        run_supplement_scores(model, tokenizer, test, args.output / "supplement",
                              args.model, args.seed, score_p0, args.score_batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=MAIN_DATA)
    parser.add_argument("--output", type=Path, default=PAPER_OUTPUTS / "runs")
    parser.add_argument("--config", type=Path, default=CONFIGS / "models.yaml")
    parser.add_argument("--model", default="qwen1p5b", choices=("qwen1p5b", "qwen7b", "llama3b"))
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--generate-batch", type=int, default=16)
    parser.add_argument("--score-batch", type=int, default=8)
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    materialize(args)


if __name__ == "__main__":
    main()
