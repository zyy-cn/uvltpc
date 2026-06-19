#!/usr/bin/env bash
set -euo pipefail
TEXT_NPZ=${TEXT_NPZ:?set TEXT_NPZ=runs/t2_context_layers/text_features_layer_m1.agg.fp16.npz}
TEXT_JSONL=${TEXT_JSONL:?set TEXT_JSONL=/path/to/phrases.jsonl or aggregated metadata jsonl}
OUT=${OUT:-runs/t3_latent_expanded}
python -m uvlt_semfield.latent_expand       --text-npz "$TEXT_NPZ"       --text-jsonl "$TEXT_JSONL"       --out-dir "$OUT"       --group-fields component_type,visual_granularity       --method both       --per-anchor 2.0       --pca-dim 16       --noise-scale 0.35       --include-anchors
