# Codex prompt for running the experiments

You are in the uvlt_semantic_field_exp repo. Do not modify DINO extraction code and do not add old Llama repository dependencies. Use HF Transformers only.

Tasks:
1. Install requirements.
2. Run scripts/00_smoke_test.sh and confirm it finishes.
3. Given VISUAL_NPZ, PHRASES, and MODEL_DIR, run T1/T2/T3.
4. For each produced text npz, run audit against VISUAL_NPZ.
5. Train translator probes for T1, best T2 layer, and T3.
6. Summarize metrics: hubness, coverage, NN distance, intrinsic dimension, collapse signs.
7. Do not download large files. Use local HF weights only. Do not call DINOv2.
