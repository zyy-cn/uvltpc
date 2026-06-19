import argparse
import json
from pathlib import Path

import numpy as np

from .utils import ensure_dir, l2_normalize, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='runs/smoke_data')
    ap.add_argument('--nv', type=int, default=2048)
    ap.add_argument('--nt', type=int, default=4096)
    ap.add_argument('--dv', type=int, default=128)
    ap.add_argument('--dt', type=int, default=256)
    ap.add_argument('--latent', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = ensure_dir(args.out_dir)
    rng = np.random.default_rng(args.seed)
    A_v = rng.normal(size=(args.latent, args.dv)).astype(np.float32)
    A_t = rng.normal(size=(args.latent, args.dt)).astype(np.float32)
    z_v = rng.normal(size=(args.nv, args.latent)).astype(np.float32)
    z_t = rng.normal(size=(args.nt, args.latent)).astype(np.float32)
    V = z_v @ A_v + 0.05 * rng.normal(size=(args.nv, args.dv)).astype(np.float32)
    T = z_t @ A_t + 0.05 * rng.normal(size=(args.nt, args.dt)).astype(np.float32)
    V = l2_normalize(V).astype(np.float32)
    T = l2_normalize(T).astype(np.float32)
    np.savez_compressed(out / 'visual_smoke.npz', features=V, weights=np.ones(args.nv, dtype=np.float32))
    np.savez_compressed(out / 'text_smoke.npz', features=T, ids=np.array([f'text_{i:06d}' for i in range(args.nt)]))
    rows = []
    types = ['texture_material', 'part_shape', 'context_surface', 'class_region']
    for i in range(args.nt):
        rows.append({'node_id': f'text_{i:06d}', 'encode_text': f'smoke phrase {i}', 'component_type': types[i % len(types)], 'weight': 1.0})
    write_jsonl(out / 'text_smoke.jsonl', rows)
    print(f'[OK] wrote smoke data to {out}')


if __name__ == '__main__':
    main()
