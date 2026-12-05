from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
OUTPUTS = ROOT / "outputs"
PAPER_OUTPUTS = OUTPUTS / "from_dataset"
RUNS = ROOT / "runs"

MAIN_DATA = DATA / "benchmark" / "main_counterfactual_5lang.jsonl"
RELATION_DIVERSITY = DATA / "external" / "relation_diversity_candidates.jsonl"
NATURAL_EDITS = DATA / "external" / "natural_edit_candidates.jsonl"
LONG_CONTEXT = DATA / "external" / "long_context_candidates.jsonl"


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
