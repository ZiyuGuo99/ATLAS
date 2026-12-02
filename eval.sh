#!/bin/bash
set -euo pipefail

CKPT="${1:-}"
TAG="${2:-$(basename "${CKPT:-run}")}"
EXTRA_ARGS=("${@:3}")
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$CKPT" || ! -d "$CKPT" ]]; then
  echo "Usage: bash $0 <checkpoint-dir> [tag] [extra_args...]" >&2
  exit 1
fi
CKPT="$(cd "$CKPT" && pwd)"

cd "$ROOT"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS="${NUM_GPUS:-${#GPU_IDS[@]}}"
  if (( NUM_GPUS > ${#GPU_IDS[@]} )); then
    NUM_GPUS="${#GPU_IDS[@]}"
  fi
else
  if [[ -z "${NUM_GPUS:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$((nvidia-smi --list-gpus 2>/dev/null || true) | wc -l | xargs)"
  fi
  NUM_GPUS="${NUM_GPUS:-8}"
  if (( NUM_GPUS < 1 )); then
    NUM_GPUS=1
  fi
  GPU_IDS=()
  for ((i = 0; i < NUM_GPUS; i++)); do
    GPU_IDS+=("$i")
  done
fi

BATCH_SIZE="${BATCH_SIZE:-1}"
MIN_PIXELS="${MIN_PIXELS:-200704}"
MAX_PIXELS="${MAX_PIXELS:-6272000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.05}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

DATASETS="${DATASETS:-vstar,wemath,spatial_relation,visual_similarity,counting,visual_correspondence,forensic_detection,iq_test,jigsaw,multi_view_reasoning}"

declare -A DATASET_PATHS=(
  [vstar]="${ROOT}/data/eval/vstar.parquet"
  [wemath]="${ROOT}/data/eval/wemath.parquet"
  [spatial_relation]="${ROOT}/data/eval/spatial_relation.parquet"
  [visual_similarity]="${ROOT}/data/eval/visual_similarity.parquet"
  [counting]="${ROOT}/data/eval/counting.parquet"
  [visual_correspondence]="${ROOT}/data/eval/visual_correspondence.parquet"
  [forensic_detection]="${ROOT}/data/eval/forensic_detection.parquet"
  [iq_test]="${ROOT}/data/eval/iq_test.parquet"
  [jigsaw]="${ROOT}/data/eval/jigsaw.parquet"
  [multi_view_reasoning]="${ROOT}/data/eval/multi_view_reasoning.parquet"
)

PIDS=()
cleanup() {
  if (( ${#PIDS[@]} > 0 )); then
    for pid in "${PIDS[@]}"; do
      kill "$pid" >/dev/null 2>&1 || true
    done
  fi
}
trap cleanup EXIT

run_dataset() {
  local name="$1"
  local data="${DATASET_PATHS[$name]:-}"
  local out="${ROOT}/results/${name}/${TAG}-${name}"

  if [[ -z "$data" ]]; then
    echo "[skip] ${name}: dataset is not defined in DATASET_PATHS"
    return
  fi

  if [[ ! -f "$data" ]]; then
    echo "[skip] ${name}: missing ${data}"
    return
  fi

  if [[ "${OVERWRITE:-0}" != "1" ]] && compgen -G "${out}/logs/predictions*.jsonl" >/dev/null; then
    echo "[skip] ${name}: existing predictions"
    return
  fi

  mkdir -p "${out}/logs"
  if [[ "${OVERWRITE:-0}" == "1" ]]; then
    rm -f "${out}/logs"/predictions_rank*.jsonl "${out}/logs"/predictions_rank*.jsonl.tmp
  fi

  echo "[eval] ${name}"
  echo "[eval] data: ${data}"
  echo "[eval] out : ${out}"

  PIDS=()
  local ov_args=()
  [[ "${OVERWRITE:-0}" == "1" ]] && ov_args+=(--overwrite)

  for ((i = 0; i < NUM_GPUS; i++)); do
    local gpu="${GPU_IDS[$i]}"
    if (( i == 0 )); then
      CUDA_VISIBLE_DEVICES="$gpu" python3 "${ROOT}/eval.py" \
        --checkpoint "$CKPT" \
        --data "$data" \
        --output-dir "$out" \
        --data-root "$ROOT" \
        --shard-idx "$i" \
        --num-shards "$NUM_GPUS" \
        --batch-size "$BATCH_SIZE" \
        --min-pixels "$MIN_PIXELS" \
        --max-pixels "$MAX_PIXELS" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --repetition-penalty "$REPETITION_PENALTY" \
        --attn-implementation "$ATTN_IMPLEMENTATION" \
        "${ov_args[@]}" \
        "${EXTRA_ARGS[@]}" &
    else
      CUDA_VISIBLE_DEVICES="$gpu" python3 "${ROOT}/eval.py" \
        --checkpoint "$CKPT" \
        --data "$data" \
        --output-dir "$out" \
        --data-root "$ROOT" \
        --shard-idx "$i" \
        --num-shards "$NUM_GPUS" \
        --batch-size "$BATCH_SIZE" \
        --min-pixels "$MIN_PIXELS" \
        --max-pixels "$MAX_PIXELS" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --repetition-penalty "$REPETITION_PENALTY" \
        --attn-implementation "$ATTN_IMPLEMENTATION" \
        "${ov_args[@]}" \
        "${EXTRA_ARGS[@]}" \
        >"${out}/logs/worker_${i}.log" 2>&1 &
    fi
    PIDS+=("$!")
  done

  local failed=0
  for ((i = 0; i < NUM_GPUS; i++)); do
    if ! wait "${PIDS[$i]}"; then
      failed=1
      if (( i > 0 )) && [[ -f "${out}/logs/worker_${i}.log" ]]; then
        echo "[error] ${name} worker ${i} failed. Last 40 lines:" >&2
        tail -n 40 "${out}/logs/worker_${i}.log" >&2
      fi
    fi
  done
  PIDS=()

  if (( failed != 0 )); then
    echo "[error] ${name} failed." >&2
    exit 1
  fi

  rm -f "${out}/logs"/worker_*.log
}

IFS=',' read -r -a SELECTED <<< "$DATASETS"

for dataset in "${SELECTED[@]}"; do
  dataset="$(echo "$dataset" | xargs)"
  [[ -z "$dataset" ]] && continue
  run_dataset "$dataset"
done

echo "[done] all selected datasets evaluated."
