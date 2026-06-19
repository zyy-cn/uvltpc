#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR=/path/to/Meta-Llama-3-8B-Instruct}
PHRASES=${PHRASES:?set PHRASES=/path/to/phrases.jsonl}
OUT=${OUT:-runs/t1_verbal}
python -m uvlt_semfield.extract_llama_features_hf       --model-dir "$MODEL_DIR"       --input-jsonl "$PHRASES"       --output-dir "$OUT"       --text-field encode_text       --layers -1       --pooling mean       --batch-size 16       --torch-dtype bf16       --device-map auto       --local-files-only       --aggregate-templates
