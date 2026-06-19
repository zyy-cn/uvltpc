import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path, max_records: Optional[int] = None) -> List[Dict]:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_records is not None and len(rows) >= max_records:
                break
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_json(path: str | Path, obj: Dict) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def load_npz_features(path: str | Path, key: str = 'features') -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    if key not in data:
        keys = list(data.keys())
        raise KeyError(f"Expected key '{key}' in {path}, found keys={keys}")
    feats = np.asarray(data[key])
    meta = {k: data[k] for k in data.keys() if k != key}
    if feats.ndim != 2:
        raise ValueError(f"Expected 2D features in {path}, got shape={feats.shape}")
    return feats, meta


def sample_rows(x: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if n <= 0 or n >= len(x):
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx]


def cosine_pair_sample(x: np.ndarray, num_pairs: int = 20000, seed: int = 0) -> Dict[str, float]:
    x = l2_normalize(x.astype(np.float32))
    n = len(x)
    if n < 2:
        return {}
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=num_pairs)
    j = rng.integers(0, n, size=num_pairs)
    mask = i != j
    sims = np.sum(x[i[mask]] * x[j[mask]], axis=1)
    d = 1.0 - sims
    return describe_vector(d, prefix='pair_cos_dist')


def describe_vector(v: np.ndarray, prefix: str = '') -> Dict[str, float]:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    pre = f'{prefix}_' if prefix else ''
    return {
        f'{pre}mean': float(np.mean(v)),
        f'{pre}std': float(np.std(v)),
        f'{pre}p01': float(np.percentile(v, 1)),
        f'{pre}p05': float(np.percentile(v, 5)),
        f'{pre}p10': float(np.percentile(v, 10)),
        f'{pre}p25': float(np.percentile(v, 25)),
        f'{pre}median': float(np.percentile(v, 50)),
        f'{pre}p75': float(np.percentile(v, 75)),
        f'{pre}p90': float(np.percentile(v, 90)),
        f'{pre}p95': float(np.percentile(v, 95)),
        f'{pre}p99': float(np.percentile(v, 99)),
        f'{pre}min': float(np.min(v)),
        f'{pre}max': float(np.max(v)),
    }


def pca_spectrum(x: np.ndarray, sample_size: int = 4096, seed: int = 0, max_dim: int = 128) -> Dict[str, float]:
    x = sample_rows(x, sample_size, seed=seed).astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    if x.shape[0] < 3:
        return {}
    # Use covariance in smaller dimension when possible.
    try:
        _, s, _ = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        return {}
    ev = s ** 2
    ev = ev / max(float(ev.sum()), 1e-12)
    c = np.cumsum(ev)
    out = {}
    for frac in [0.5, 0.8, 0.9, 0.95, 0.99]:
        out[f'pca_dim_{int(frac*100)}'] = int(np.searchsorted(c, frac) + 1)
    out['pca_top1_ratio'] = float(ev[0])
    out['pca_top10_ratio'] = float(ev[:10].sum())
    return out


def knn_stats(x: np.ndarray, k: int = 20, sample_size: int = 4096, seed: int = 0) -> Dict[str, float]:
    from sklearn.neighbors import NearestNeighbors
    x = sample_rows(x, sample_size, seed=seed).astype(np.float32)
    x = l2_normalize(x)
    n = len(x)
    if n <= k + 1:
        return {}
    nn = NearestNeighbors(n_neighbors=k + 1, metric='cosine', algorithm='auto')
    nn.fit(x)
    dist, ind = nn.kneighbors(x, return_distance=True)
    # Remove self neighbor.
    dist = dist[:, 1:]
    ind = ind[:, 1:]
    out = describe_vector(dist.reshape(-1), prefix=f'knn{k}_cos_dist')
    counts = np.bincount(ind.reshape(-1), minlength=n)
    out.update(describe_vector(counts.astype(np.float32), prefix=f'knn{k}_hub_count'))
    out[f'knn{k}_hub_top1pct_share'] = float(np.sort(counts)[-max(1, n // 100):].sum() / max(counts.sum(), 1))
    out[f'knn{k}_hub_gini'] = float(gini(counts.astype(np.float64)))
    return out


def gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if np.all(x == 0):
        return 0.0
    if np.min(x) < 0:
        x = x - np.min(x)
    x = np.sort(x)
    n = len(x)
    return float((2 * np.arange(1, n + 1) @ x) / (n * x.sum()) - (n + 1) / n)


def coverage_by_nn(query: np.ndarray, target: np.ndarray, k: int = 1, sample_query: int = 8192, sample_target: int = 8192, seed: int = 0) -> Dict[str, float]:
    from sklearn.neighbors import NearestNeighbors
    q = sample_rows(query, sample_query, seed=seed).astype(np.float32)
    t = sample_rows(target, sample_target, seed=seed + 13).astype(np.float32)
    q = l2_normalize(q)
    t = l2_normalize(t)
    nn = NearestNeighbors(n_neighbors=k, metric='cosine')
    nn.fit(t)
    dist, ind = nn.kneighbors(q, return_distance=True)
    counts = np.bincount(ind.reshape(-1), minlength=len(t))
    return {
        'nn_cos_dist_mean': float(dist.mean()),
        'nn_cos_dist_median': float(np.median(dist)),
        'target_coverage_at1': float(np.mean(counts > 0)),
        'target_hub_top1pct_share': float(np.sort(counts)[-max(1, len(t)//100):].sum() / max(counts.sum(), 1)),
        'target_hub_gini': float(gini(counts.astype(np.float64))),
    }
