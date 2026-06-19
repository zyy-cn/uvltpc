\
    import argparse, json
    from pathlib import Path
    import numpy as np
    from sklearn.decomposition import PCA
    from .utils import ensure_dir, read_jsonl, write_jsonl, write_json, load_npz_features, l2_normalize

    def group_key(row, fields):
        vals=[]
        for f in fields:
            v=row.get(f,'unknown')
            if isinstance(v, list): v='|'.join(map(str,v))
            vals.append(str(v))
        return '::'.join(vals)

    def load_meta(path, n):
        if path and Path(path).exists():
            rows=read_jsonl(path)
        else:
            rows=[{'node_id':f'text_{i:06d}','component_type':'unknown','visual_granularity':'unknown'} for i in range(n)]
        if len(rows) != n:
            raise ValueError(f'metadata rows {len(rows)} != features {n}')
        return rows

    def choose_pairs(idxs, count, rng):
        if len(idxs)<2: return []
        a=rng.choice(idxs, size=count, replace=True)
        b=rng.choice(idxs, size=count, replace=True)
        return list(zip(a,b))

    def main():
        ap=argparse.ArgumentParser(description='T3 latent semantic field expansion from LLM phrase anchors.')
        ap.add_argument('--text-npz', required=True)
        ap.add_argument('--text-jsonl', default=None)
        ap.add_argument('--out-dir', required=True)
        ap.add_argument('--group-fields', default='component_type,visual_granularity')
        ap.add_argument('--method', choices=['interpolate','pca_gaussian','both'], default='both')
        ap.add_argument('--per-anchor', type=float, default=2.0, help='Approx latent points per anchor, distributed within groups.')
        ap.add_argument('--max-per-group', type=int, default=2000)
        ap.add_argument('--min-group-size', type=int, default=4)
        ap.add_argument('--pca-dim', type=int, default=16)
        ap.add_argument('--noise-scale', type=float, default=0.35)
        ap.add_argument('--seed', type=int, default=0)
        ap.add_argument('--include-anchors', action='store_true')
        args=ap.parse_args()
        out=ensure_dir(args.out_dir)
        x, meta_npz=load_npz_features(args.text_npz)
        x=l2_normalize(x.astype(np.float32))
        rows=load_meta(args.text_jsonl, len(x))
        rng=np.random.default_rng(args.seed)
        fields=[f.strip() for f in args.group_fields.split(',') if f.strip()]
        groups={}
        for i,r in enumerate(rows): groups.setdefault(group_key(r,fields),[]).append(i)
        latent=[]; lrows=[]
        for g, idxs in groups.items():
            if len(idxs) < args.min_group_size: continue
            n_new=min(args.max_per_group, max(1, int(round(len(idxs)*args.per_anchor))))
            half = n_new//2 if args.method=='both' else n_new
            if args.method in ['interpolate','both']:
                for m,(a,b) in enumerate(choose_pairs(idxs, half, rng)):
                    alpha=float(rng.uniform(0.15,0.85))
                    z=alpha*x[a]+(1-alpha)*x[b]
                    latent.append(z)
                    lrows.append({'node_id':f'latent_interp_{len(lrows):08d}','source_method':'interpolate','group_key':g,'source_ids':[rows[a].get('node_id'), rows[b].get('node_id')],'alpha':alpha,'component_type':rows[a].get('component_type','unknown'),'visual_granularity':rows[a].get('visual_granularity','unknown'),'is_latent':True})
            if args.method in ['pca_gaussian','both']:
                count=n_new-half if args.method=='both' else n_new
                X=x[idxs]
                p=min(args.pca_dim, X.shape[0]-1, X.shape[1])
                if p<1: continue
                pca=PCA(n_components=p, random_state=args.seed).fit(X)
                ev=np.sqrt(np.maximum(pca.explained_variance_,1e-8))
                for m in range(count):
                    base_i=int(rng.choice(idxs))
                    coeff=rng.normal(0, args.noise_scale, size=p) * ev
                    z=x[base_i] + coeff @ pca.components_
                    latent.append(z)
                    lrows.append({'node_id':f'latent_pca_{len(lrows):08d}','source_method':'pca_gaussian','group_key':g,'source_ids':[rows[base_i].get('node_id')],'component_type':rows[base_i].get('component_type','unknown'),'visual_granularity':rows[base_i].get('visual_granularity','unknown'),'is_latent':True})
        if latent:
            z=l2_normalize(np.stack(latent,0).astype(np.float32))
        else:
            z=np.zeros((0,x.shape[1]), dtype=np.float32)
        if args.include_anchors:
            out_feats=np.concatenate([x,z],0).astype(np.float16)
            out_rows=[dict(r, is_latent=False) for r in rows] + lrows
        else:
            out_feats=z.astype(np.float16); out_rows=lrows
        np.savez_compressed(out/'latent_text_features.fp16.npz', features=out_feats, ids=np.array([r['node_id'] for r in out_rows]))
        write_jsonl(out/'latent_text_metadata.jsonl', out_rows)
        write_json(out/'manifest.json', {'input_npz':args.text_npz,'input_jsonl':args.text_jsonl,'num_anchors':len(x),'num_latent':len(lrows),'num_output':len(out_rows),'method':args.method,'group_fields':fields,'per_anchor':args.per_anchor,'include_anchors':args.include_anchors})
        print(f'[OK] latent features {out_feats.shape} -> {out}')
    if __name__=='__main__': main()
