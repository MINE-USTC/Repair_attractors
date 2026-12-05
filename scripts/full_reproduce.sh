#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON:-python3}"
DATASET="${BENCHMARK:-$ROOT/data/benchmark/main_counterfactual_5lang.jsonl}"
RUN_DIR="${RUN_DIR:-$ROOT/outputs/from_dataset/runs}"
TABLE_DIR="${OUT_DIR:-$ROOT/outputs/from_dataset/tables}"
FIGURE_DIR="${FIG_DIR:-$ROOT/outputs/from_dataset/figures}"
REPAIR_COHORT="$RUN_DIR/repair_methods/cohort.csv"
DEVICE="${REPLAY_DEVICE:-cuda:0}"
EASYEDIT_ROOT="${EASYEDIT_ROOT:-$RUN_DIR/vendor/EasyEdit}"

if [[ ! -f "$DATASET" && -z "${BENCHMARK:-}" ]]; then
  mkdir -p "$(dirname "$DATASET")"
  curl --fail --location --silent --show-error --retry 3 --retry-all-errors --connect-timeout 20 \
    https://huggingface.co/datasets/anonymous-769/repair-attractors/resolve/3158166580d46cf387643ec20db35b81e4456878/main_counterfactual_5lang.jsonl \
    --output "$DATASET.download"
  mv "$DATASET.download" "$DATASET"
fi

if [[ ! -d "$EASYEDIT_ROOT/easyeditor" ]]; then
  commit=5c519afb14e39c7f70bc5536ebd777a62d8493bf
  mkdir -p "$(dirname "$EASYEDIT_ROOT")"
  checkout=$(mktemp -d "${EASYEDIT_ROOT}.download.XXXXXX")
  curl --fail --location --silent --show-error --retry 3 --retry-all-errors --connect-timeout 20 \
    "https://codeload.github.com/zjunlp/EasyEdit/tar.gz/$commit" --output "$checkout/source.tar.gz"
  tar -xzf "$checkout/source.tar.gz" --strip-components=1 --wildcards -C "$checkout" '*/easyeditor/*'
  rm "$checkout/source.tar.gz"
  (cd "$checkout" && git apply "$ROOT/configs/easyedit/qwen-2026.patch")
  mv "$checkout" "$EASYEDIT_ROOT"
fi

declare -A models=(
  [qwen1p5b]=Qwen2.5-1.5B-Instruct
  [qwen7b]=Qwen2.5-7B-Instruct
  [llama3b]=Llama-3.2-3B-Instruct
)

"$PYTHON_BIN" -m repair_attractors.paper_data --data "$DATASET" --output "$RUN_DIR"
"$PYTHON_BIN" -m repair_attractors.paper_surface --output "$TABLE_DIR"
"$PYTHON_BIN" -m repair_attractors.paper_repair_cohort --data "$DATASET" --output "$REPAIR_COHORT"

for model in qwen1p5b qwen7b llama3b; do
  checkpoint=()
  if [[ -n "${MODEL_ROOT:-}" ]]; then
    checkpoint=(--checkpoint "$MODEL_ROOT/${models[$model]}")
  fi
  for seed in 421 422 423; do
    "$PYTHON_BIN" -m repair_attractors.paper_replay \
      --data "$DATASET" --output "$RUN_DIR" --model "$model" --seed "$seed" \
      --device "$DEVICE" --supplement "${checkpoint[@]}"
  done
done

base_model=()
mechanism_base=()
if [[ -n "${MODEL_ROOT:-}" ]]; then
  base_model=(--base-model "$MODEL_ROOT/${models[qwen1p5b]}")
  mechanism_base=(--checkpoint "$MODEL_ROOT/${models[qwen1p5b]}")
fi
"$PYTHON_BIN" -m repair_attractors.paper_repair_methods \
  --data "$DATASET" --cohort "$REPAIR_COHORT" --adapter "$RUN_DIR/checkpoints/qwen1p5b_421.pt" \
  --output "$RUN_DIR/repair_methods" --device "$DEVICE" "${base_model[@]}"
read -r -a recent_methods <<< "${RECENT_EDIT_METHODS-EAMET SPHERE}"
extra_metrics=()
for method in ROME MEMIT "${recent_methods[@]}"; do
  case "$method" in
    ROME|MEMIT) hparams="$ROOT/configs/easyedit/${method,,}_hparams.json" ;;
    EAMET|SPHERE)
      hparams="$ROOT/configs/easyedit/${method,,}_qwen1p5b.yaml"
      extra_metrics+=(--additional-method "$method")
      ;;
  esac
  "$PYTHON_BIN" -m repair_attractors.paper_parameter_edits "$method" \
    --data "$DATASET" --cohort "$REPAIR_COHORT" --output "$RUN_DIR/repair_methods" \
    --easyedit "$EASYEDIT_ROOT" --hparams "$hparams" --stats-dir "$RUN_DIR/easyedit_stats" \
    --device "$DEVICE" "${base_model[@]}"
done
"$PYTHON_BIN" -m repair_attractors.paper_repair_metrics --results "$RUN_DIR/repair_methods" \
  --table-only --output "$TABLE_DIR/table_01_repair_methods.csv" "${extra_metrics[@]}"
"$PYTHON_BIN" -m repair_attractors.paper_scope --runs "$RUN_DIR" --output "$TABLE_DIR" \
  --repair-cohort "$REPAIR_COHORT"
"$PYTHON_BIN" -m repair_attractors.paper_supplement --runs "$RUN_DIR" --tables "$TABLE_DIR"
"$PYTHON_BIN" -m repair_attractors.paper_mechanism --data "$DATASET" \
  --promptaug "$RUN_DIR/checkpoints/qwen1p5b_421.pt" --output "$RUN_DIR/mechanism" \
  --candidates "$RUN_DIR/candidates_qwen1p5b_421.csv.gz" \
  --device "$DEVICE" "${mechanism_base[@]}"
"$PYTHON_BIN" -m repair_attractors.camera_ready --runs "$RUN_DIR" --tables "$TABLE_DIR" --figures "$FIGURE_DIR"

CROSS_METHOD_DIR="$RUN_DIR/cross_method"
cross_method_args=(
  --data "$DATASET" --cohort "$REPAIR_COHORT" --output "$CROSS_METHOD_DIR"
  --adapter "$RUN_DIR/mechanism/diagnostic_promptaug_paper.pt"
  --easyedit "$EASYEDIT_ROOT" --stats-dir "$RUN_DIR/easyedit_stats" --device "$DEVICE"
)
for method in PromptAug ROME EAMET summarize; do
  "$PYTHON_BIN" -m repair_attractors.paper_cross_method "$method" "${cross_method_args[@]}" "${mechanism_base[@]}"
done
