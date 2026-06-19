# Data Format

## Visual support points

Required `.npz` key:
- `features`: `[N_v, D_v]`, DINO visual support points, e.g. k-means centroids or core visual modes.

Optional keys:
- `weights`: `[N_v]`, cluster mass/core mass.
- `ids`: `[N_v]`, cluster ids.

This project does not extract DINO features.

## Text phrase JSONL

Required field:
- `encode_text`: clean positive phrase to encode.

Recommended fields:
- `node_id`
- `component_type`
- `visual_granularity`
- `parent_classes`
- `weight`

Do not put negative strings such as `not road` inside `encode_text`.
