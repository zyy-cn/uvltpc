\
    import argparse, json
    from pathlib import Path
    from .utils import write_json

    def load_json(path):
        with open(path,'r',encoding='utf-8') as f: return json.load(f)

    def flatten(prefix, obj, out):
        if isinstance(obj, dict):
            for k,v in obj.items(): flatten(f'{prefix}.{k}' if prefix else k, v, out)
        elif isinstance(obj, (int,float,str,bool)) or obj is None:
            out[prefix]=obj

    def main():
        ap=argparse.ArgumentParser()
        ap.add_argument('--run-dirs', nargs='+', required=True, help='Dirs containing audit_metrics.json or eval_metrics.json')
        ap.add_argument('--out-json', required=True)
        args=ap.parse_args()
        rows=[]
        for d in args.run_dirs:
            p=Path(d)
            row={'run_dir':str(p)}
            for name in ['audit_metrics.json','eval_metrics.json','train_metrics.json','manifest.json']:
                f=p/name
                if f.exists():
                    flat={}; flatten(name.replace('.json',''), load_json(f), flat); row.update(flat)
            rows.append(row)
        write_json(args.out_json, {'runs':rows})
        print(f'[OK] wrote {args.out_json}')
    if __name__=='__main__': main()
