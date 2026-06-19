import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import trange

from .utils import ensure_dir, load_npz_features, l2_normalize, coverage_by_nn, write_json


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=1024, depth=3, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            d = hidden_dim
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class Disc(nn.Module):
    def __init__(self, dim, hidden_dim=512, depth=3):
        super().__init__()
        layers = []
        d = dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden_dim), nn.LeakyReLU(0.2)]
            d = hidden_dim
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).view(-1)


def sample_batch(x, bs):
    idx = torch.randint(0, x.shape[0], (bs,), device=x.device)
    return x[idx]


def wgan_gp(disc, real, fake, gp_weight=10.0):
    bs = real.shape[0]
    eps = torch.rand(bs, 1, device=real.device)
    inter = eps * real + (1 - eps) * fake.detach()
    inter.requires_grad_(True)
    pred = disc(inter)
    grad = torch.autograd.grad(pred.sum(), inter, create_graph=True, retain_graph=True, only_inputs=True)[0]
    gp = ((grad.norm(2, dim=1) - 1.0) ** 2).mean() * gp_weight
    d_loss = disc(fake.detach()).mean() - disc(real).mean() + gp
    return d_loss, gp.detach()


def gram_geo_loss(x, y, max_n=128):
    # Preserve pairwise cosine geometry inside a batch.
    if x.shape[0] > max_n:
        idx = torch.randperm(x.shape[0], device=x.device)[:max_n]
        x = x[idx]
        y = y[idx]
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    gx = x @ x.t()
    gy = y @ y.t()
    return F.mse_loss(gy, gx)


def variance_loss(z, eps=1e-4, target_std=0.2):
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(target_std - std).mean()


def quick_metrics(t2v, v2t, V_np, T_np, device, sample=4096):
    rng = np.random.default_rng(0)
    v_idx = rng.choice(len(V_np), size=min(sample, len(V_np)), replace=False)
    t_idx = rng.choice(len(T_np), size=min(sample, len(T_np)), replace=False)
    with torch.no_grad():
        V = torch.from_numpy(V_np[v_idx]).float().to(device)
        T = torch.from_numpy(T_np[t_idx]).float().to(device)
        Tm = t2v(T).cpu().numpy()
        Vm = v2t(V).cpu().numpy()
    out = {}
    out.update({f't2v_{k}': v for k, v in coverage_by_nn(Tm, V_np, sample_query=sample, sample_target=sample).items()})
    out.update({f'v2t_{k}': v for k, v in coverage_by_nn(Vm, T_np, sample_query=sample, sample_target=sample).items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visual-npz', required=True)
    ap.add_argument('--text-npz', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--hidden-dim', type=int, default=1024)
    ap.add_argument('--disc-hidden-dim', type=int, default=512)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--disc-lr', type=float, default=1e-4)
    ap.add_argument('--disc-steps', type=int, default=2)
    ap.add_argument('--lambda-cycle', type=float, default=5.0)
    ap.add_argument('--lambda-geo', type=float, default=2.0)
    ap.add_argument('--lambda-var', type=float, default=0.1)
    ap.add_argument('--gp-weight', type=float, default=10.0)
    ap.add_argument('--gan-mode', choices=['bce','wgan-gp'], default='bce')
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--eval-sample', type=int, default=4096)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num-threads', type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    V_np, _ = load_npz_features(args.visual_npz)
    T_np, _ = load_npz_features(args.text_npz)
    V_np = l2_normalize(V_np.astype(np.float32))
    T_np = l2_normalize(T_np.astype(np.float32))
    dv = V_np.shape[1]
    dt = T_np.shape[1]

    device = torch.device(args.device)
    V = torch.from_numpy(V_np).float().to(device)
    T = torch.from_numpy(T_np).float().to(device)

    t2v = MLP(dt, dv, args.hidden_dim, args.depth).to(device)
    v2t = MLP(dv, dt, args.hidden_dim, args.depth).to(device)
    dv_disc = Disc(dv, hidden_dim=args.disc_hidden_dim).to(device)
    dt_disc = Disc(dt, hidden_dim=args.disc_hidden_dim).to(device)

    opt_g = torch.optim.AdamW(list(t2v.parameters()) + list(v2t.parameters()), lr=args.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(list(dv_disc.parameters()) + list(dt_disc.parameters()), lr=args.disc_lr, betas=(0.5, 0.9))

    log_path = out_dir / 'train_log.jsonl'
    log_f = open(log_path, 'w', encoding='utf-8')

    pbar = trange(1, args.steps + 1, desc='train')
    last = {}
    for step in pbar:
        gp_v = torch.tensor(0.0, device=device)
        gp_t = torch.tensor(0.0, device=device)
        for _ in range(args.disc_steps):
            real_v = sample_batch(V, args.batch_size)
            real_t = sample_batch(T, args.batch_size)
            with torch.no_grad():
                fake_v = t2v(real_t)
                fake_t = v2t(real_v)
            if args.gan_mode == 'wgan-gp':
                dloss_v, gp_v = wgan_gp(dv_disc, real_v, fake_v, args.gp_weight)
                dloss_t, gp_t = wgan_gp(dt_disc, real_t, fake_t, args.gp_weight)
                dloss = dloss_v + dloss_t
            else:
                dloss_v = F.softplus(dv_disc(fake_v)).mean() + F.softplus(-dv_disc(real_v)).mean()
                dloss_t = F.softplus(dt_disc(fake_t)).mean() + F.softplus(-dt_disc(real_t)).mean()
                dloss = dloss_v + dloss_t
            opt_d.zero_grad(set_to_none=True)
            dloss.backward()
            opt_d.step()

        real_v = sample_batch(V, args.batch_size)
        real_t = sample_batch(T, args.batch_size)
        fake_v = t2v(real_t)
        fake_t = v2t(real_v)
        if args.gan_mode == 'wgan-gp':
            adv = -dv_disc(fake_v).mean() - dt_disc(fake_t).mean()
        else:
            adv = F.softplus(-dv_disc(fake_v)).mean() + F.softplus(-dt_disc(fake_t)).mean()
        cyc_t = v2t(fake_v)
        cyc_v = t2v(fake_t)
        cycle = F.mse_loss(cyc_t, real_t) + F.mse_loss(cyc_v, real_v)
        geo = gram_geo_loss(real_t, fake_v) + gram_geo_loss(real_v, fake_t)
        var = variance_loss(fake_v) + variance_loss(fake_t)
        gloss = adv + args.lambda_cycle * cycle + args.lambda_geo * geo + args.lambda_var * var
        opt_g.zero_grad(set_to_none=True)
        gloss.backward()
        torch.nn.utils.clip_grad_norm_(list(t2v.parameters()) + list(v2t.parameters()), 5.0)
        opt_g.step()

        if step % args.log_every == 0 or step == 1:
            last = {
                'step': step,
                'g_loss': float(gloss.detach().cpu()),
                'd_loss': float(dloss.detach().cpu()),
                'adv': float(adv.detach().cpu()),
                'cycle': float(cycle.detach().cpu()),
                'geo': float(geo.detach().cpu()),
                'var': float(var.detach().cpu()),
                'gp_v': float(gp_v.cpu()),
                'gp_t': float(gp_t.cpu()),
            }
            log_f.write(json.dumps(last) + '\n')
            log_f.flush()
            pbar.set_postfix({k: round(v, 4) for k, v in last.items() if k != 'step'})

        if step % args.eval_every == 0 or step == args.steps:
            metrics = quick_metrics(t2v, v2t, V_np, T_np, device, sample=args.eval_sample)
            rec = {'step': step, **{f'eval_{k}': v for k, v in metrics.items()}}
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()

    log_f.close()
    ckpt = {
        't2v': t2v.state_dict(),
        'v2t': v2t.state_dict(),
        'config': {
            'dt': dt, 'dv': dv, 'hidden_dim': args.hidden_dim, 'depth': args.depth,
            'visual_npz': args.visual_npz, 'text_npz': args.text_npz,
        },
    }
    torch.save(ckpt, out_dir / 'checkpoint.pt')
    final_metrics = quick_metrics(t2v, v2t, V_np, T_np, device, sample=args.eval_sample)
    write_json(out_dir / 'final_metrics.json', final_metrics)
    print(f'[OK] saved checkpoint and metrics to {out_dir}')


if __name__ == '__main__':
    main()
