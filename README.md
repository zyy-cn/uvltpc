# UVLT Latent Semantic Field Experiments

This is an independent experimental project for testing whether an LLM-induced semantic point cloud can be aligned to a DINOv2 dense visual-mode point cloud without paired image-text supervision.

It is intentionally independent from the old prototype-level UVLT code.

## Three experiments

### T1: Verbal phrase anchors
Clean, positive, visually observable phrases are encoded directly by a HF decoder-only LLM such as Llama3.

Purpose: baseline for the verbal/text surface bottleneck.

### T2: Contextual hidden-state manifold
Each phrase is encoded under multiple visual-context templates and multiple hidden layers.

Purpose: test whether decoder-only LLM hidden states expose a more stable semantic manifold than direct final-layer phrase means.

### T3: Anchored latent expansion
Latent semantic support points are generated around T2 verbal anchors by within-group interpolation and local PCA/Gaussian sampling.

Purpose: test whether continuous latent expansion improves geometry compatibility with the DINO visual field.

## Data assumptions

Visual side is precomputed. This project does not call DINOv2.

Expected visual `.npz`:
```python
np.savez('visual_modes_k4096.npz', features=centroids, weights=cluster_size)
```

Text side is a JSONL phrase bank:
```json
{"node_id":"p0001", "encode_text":"soft white fabric surface", "component_type":"texture_material", "visual_granularity":"region_texture", "weight":1.0}
```

## Quick smoke test

```bash
pip install -r requirements.txt
bash scripts/00_smoke_test.sh
```

## Real run

T1:
```bash
MODEL_DIR=/weights/Meta-Llama-3-8B-Instruct     PHRASES=/path/to/cocostuff_20k_visual_component_phrases.jsonl     OUT=runs/t1_verbal     bash scripts/01_t1_verbal.sh
```

T2:
```bash
MODEL_DIR=/weights/Meta-Llama-3-8B-Instruct     PHRASES=/path/to/cocostuff_20k_visual_component_phrases.jsonl     OUT=runs/t2_context_layers     bash scripts/02_t2_context_layers.sh
```

T3 from a selected T2 layer:
```bash
TEXT_NPZ=runs/t2_context_layers/text_features_layer_m1.agg.fp16.npz     TEXT_JSONL=/path/to/cocostuff_20k_visual_component_phrases.jsonl     OUT=runs/t3_latent_m1     bash scripts/03_t3_latent_expand.sh
```

Audit:
```bash
VISUAL_NPZ=/path/to/visual_modes_k4096.npz     TEXT_NPZ=runs/t3_latent_m1/latent_text_features.fp16.npz     TEXT_JSONL=runs/t3_latent_m1/latent_text_metadata.jsonl     OUT=runs/audit_t3_m1     bash scripts/04_audit_cloud.sh
```

Translator probe:
```bash
VISUAL_NPZ=/path/to/visual_modes_k4096.npz     TEXT_NPZ=runs/t3_latent_m1/latent_text_features.fp16.npz     OUT=runs/probe_t3_m1     bash scripts/05_train_probe.sh
```

## What to compare

Compare T1/T2/T3 on:
- text hubness
- intrinsic dimension
- V/T nearest-neighbor coverage
- translator collapse risk
- local geometry preservation
- visual coverage after mapping

T3 is useful only if it improves coverage/hubness/translator stability without collapsing into arbitrary vectors.
