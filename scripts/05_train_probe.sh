#!/usr/bin/env bash
set -euo pipefail
VISUAL_NPZ=${VISUAL_NPZ:?set VISUAL_NPZ=/path/to/visual_modes_k4096.npz}
TEXT_NPZ=${TEXT_NPZ:?set TEXT_NPZ=/path/to/text_features.npz}
OUT=${OUT:-runs/t2v_probe}
python -m uvlt_semfield.train_unpaired_translator       --visual-npz "$VISUAL_NPZ"       --text-npz "$TEXT_NPZ"       --out-dir "$OUT"       --steps 5000       --batch-size 512       --hidden-dim 1024       --lr 1e-4       --lambda-cycle 5.0       --lambda-geo 2.0       --lambda-var 0.1       --disc-steps 2       --device cuda
