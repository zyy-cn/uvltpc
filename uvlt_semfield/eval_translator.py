import argparse

import numpy as np
import torch

from .train_unpaired_translator import MLP
from .utils import ensure_dir, load_npz_features, l2_normalize, coverage_by_nn, cosine_pair_sample, knn_stats, write_json


@torch.inference_mode()
def map_in_chunks(model, x_np, device, batch_size=4096):
    outs = []
    for i in range(0, len(x_np), batch_size):
        x = torch.from_numpy(x_np[i:i+batch_size]).float().to(device)
        outs.append(model(x).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visual-npz', required=True)
    ap.add_argument('--text-npz', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sample-size', type=int, default=4096)
    ap.add_argument('--batch-size', type=int, default=4096)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--num-threads', type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.num_threads))
    out_dir = ensure_dir(args.out_dir)
    V, _ = load_npz_features(args.visual_npz)
    T, _ = load_npz_features(args.text_npz)
    V = l2_normalize(V.astype(np.float32))
    T = l2_normalize(T.astype(np.float32))

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    cfg = ckpt['config']
    device = torch.device(args.device)
    t2v = MLP(cfg['dt'], cfg['dv'], cfg['hidden_dim'], cfg.get('depth', 3)).to(device)
    v2t = MLP(cfg['dv'], cfg['dt'], cfg['hidden_dim'], cfg.get('depth', 3)).to(device)
    t2v.load_state_dict(ckpt['t2v'])
    v2t.load_state_dict(ckpt['v2t'])
    t2v.eval(); v2t.eval()

    Tm = map_in_chunks(t2v, T, device, batch_size=args.batch_size)
    Vm = map_in_chunks(v2t, V, device, batch_size=args.batch_size)

    metrics = {}
    metrics.update({f't2v_{k}': v for k, v in coverage_by_nn(Tm, V, sample_query=args.sample_size, sample_target=args.sample_size).items()})
    metrics.update({f'v2t_{k}': v for k, v in coverage_by_nn(Vm, T, sample_query=args.sample_size, sample_target=args.sample_size).items()})
    metrics['mapped_text_shape'] = list(Tm.shape)
    metrics['mapped_visual_shape'] = list(Vm.shape)
    metrics.update({f't2v_mapped_{k}': v for k, v in cosine_pair_sample(Tm, seed=1).items()})
    metrics.update({f'visual_ref_{k}': v for k, v in cosine_pair_sample(V, seed=1).items()})
    metrics.update({f't2v_mapped_{k}': v for k, v in knn_stats(Tm, sample_size=args.sample_size, seed=2).items()})
    metrics.update({f'visual_ref_{k}': v for k, v in knn_stats(V, sample_size=args.sample_size, seed=2).items()})

    np.savez_compressed(out_dir / 'mapped_text_to_visual.fp16.npz', features=Tm.astype(np.float16))
    np.savez_compressed(out_dir / 'mapped_visual_to_text.fp16.npz', features=Vm.astype(np.float16))
    write_json(out_dir / 'eval_metrics.json', metrics)
    print(f'[OK] wrote eval to {out_dir}')


if __name__ == '__main__':
    main()
