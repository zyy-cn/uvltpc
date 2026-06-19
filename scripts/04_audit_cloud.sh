#!/usr/bin/env bash
set -euo pipefail
VISUAL_NPZ=${VISUAL_NPZ:?set VISUAL_NPZ=/path/to/visual_modes_k4096.npz}
TEXT_NPZ=${TEXT_NPZ:?set TEXT_NPZ=/path/to/text_features.npz}
TEXT_JSONL=${TEXT_JSONL:-}
OUT=${OUT:-runs/audit}
ARGS=(--visual-npz "$VISUAL_NPZ" --text-npz "$TEXT_NPZ" --out-dir "$OUT" --sample-size 4096 --knn-k 20)
if [[ -n "$TEXT_JSONL" ]]; then ARGS+=(--text-jsonl "$TEXT_JSONL"); fi
python -m uvlt_semfield.audit_clouds "${ARGS[@]}"
