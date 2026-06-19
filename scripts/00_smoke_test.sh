#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m uvlt_semfield.make_smoke_data --out-dir runs/smoke_data --dv 64 --dt 96 --nv 512 --nt 700
python -m uvlt_semfield.audit_clouds --visual-npz runs/smoke_data/visual_smoke.npz --text-npz runs/smoke_data/text_smoke.npz --out-dir runs/smoke_audit --sample-size 512 --knn-k 10
python -m uvlt_semfield.train_unpaired_translator --visual-npz runs/smoke_data/visual_smoke.npz --text-npz runs/smoke_data/text_smoke.npz --out-dir runs/smoke_train --steps 10 --batch-size 128 --hidden-dim 128 --device cpu
python -m uvlt_semfield.eval_translator --visual-npz runs/smoke_data/visual_smoke.npz --text-npz runs/smoke_data/text_smoke.npz --checkpoint runs/smoke_train/checkpoint.pt --out-dir runs/smoke_eval --sample-size 512 --device cpu
echo '[OK] smoke test finished.'
