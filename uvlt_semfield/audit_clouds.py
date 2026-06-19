import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .utils import (
    cosine_pair_sample,
    ensure_dir,
    knn_stats,
    load_npz_features,
    pca_spectrum,
    read_jsonl,
    write_json,
    l2_normalize,
)


def metadata_type_distribution(rows, key='component_type'):
    cnt = Counter()
    weight = defaultdict(float)
    for r in rows:
        v = r.get(key, 'unknown') or 'unknown'
        cnt[v] += 1
        try:
            w = float(r.get('weight', 1.0))
        except Exception:
            w = 1.0
        weight[v] += w
    total = sum(cnt.values()) or 1
    wtotal = sum(weight.values()) or 1.0
    out = []
    for k, v in cnt.most_common():
        out.append({'type': k, 'count': v, 'ratio': v / total, 'weight_sum': weight[k], 'weight_ratio': weight[k] / wtotal})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visual-npz', required=True)
    ap.add_argument('--text-npz', required=True)
    ap.add_argument('--text-jsonl', default=None)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sample-size', type=int, default=4096)
    ap.add_argument('--knn-k', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    v, vmeta = load_npz_features(args.visual_npz)
    t, tmeta = load_npz_features(args.text_npz)
    v = l2_normalize(v.astype(np.float32))
    t = l2_normalize(t.astype(np.float32))

    result = {
        'visual': {'path': args.visual_npz, 'shape': list(v.shape)},
        'text': {'path': args.text_npz, 'shape': list(t.shape)},
        'notes': [
            'Visual and text features may have different dimensions; raw cross-cosine is intentionally not computed.',
            'This audit compares within-cloud geometry: pairwise distances, kNN density/hubness, and PCA spectrum.',
        ],
    }

    for name, x in [('visual', v), ('text', t)]:
        result[name].update(cosine_pair_sample(x, num_pairs=50000, seed=args.seed))
        result[name].update(knn_stats(x, k=args.knn_k, sample_size=args.sample_size, seed=args.seed))
        result[name].update(pca_spectrum(x, sample_size=args.sample_size, seed=args.seed))

    if 'weights' in vmeta:
        w = np.asarray(vmeta['weights']).astype(float)
        result['visual']['weight_sum'] = float(w.sum())
        result['visual']['weight_mean'] = float(w.mean())
        result['visual']['weight_p90'] = float(np.percentile(w, 90))
        result['visual']['weight_max'] = float(w.max())

    if args.text_jsonl:
        rows = read_jsonl(args.text_jsonl)
        dist = metadata_type_distribution(rows, key='component_type')
        with open(out_dir / 'type_distribution.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['type', 'count', 'ratio', 'weight_sum', 'weight_ratio'])
            writer.writeheader()
            writer.writerows(dist)
        result['text']['component_type_distribution_top'] = dist[:20]

        gran = metadata_type_distribution(rows, key='visual_granularity')
        with open(out_dir / 'granularity_distribution.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['type', 'count', 'ratio', 'weight_sum', 'weight_ratio'])
            writer.writeheader()
            writer.writerows(gran)
        result['text']['visual_granularity_distribution_top'] = gran[:20]

    write_json(out_dir / 'cloud_audit.json', result)

    md = []
    md.append('# Cloud Audit Summary\n')
    md.append(f"Visual: `{args.visual_npz}` shape={v.shape}\n")
    md.append(f"Text: `{args.text_npz}` shape={t.shape}\n")
    md.append('\n## Key numbers\n')
    for name in ['visual', 'text']:
        r = result[name]
        md.append(f"### {name}\n")
        keys = [
            f'knn{args.knn_k}_cos_dist_median',
            f'knn{args.knn_k}_cos_dist_p90',
            f'knn{args.knn_k}_hub_top1pct_share',
            f'knn{args.knn_k}_hub_gini',
            'pca_dim_90',
            'pca_top10_ratio',
            'pair_cos_dist_median',
        ]
        for k in keys:
            if k in r:
                md.append(f'- {k}: {r[k]}\n')
    md.append('\n## Interpretation checklist\n')
    md.append('- Text hubness much higher than visual hubness: phrase bank is too generic or redundant.\n')
    md.append('- Text PCA intrinsic dimension much lower than visual: text cloud may be too collapsed/coarse.\n')
    md.append('- Visual kNN distances much smaller than text: text field may need more fine-grained phrases.\n')
    (out_dir / 'cloud_audit_summary.md').write_text(''.join(md), encoding='utf-8')
    print(f'[OK] wrote audit to {out_dir}')


if __name__ == '__main__':
    main()
