\
    import argparse, json
    from pathlib import Path
    from typing import List, Dict
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from .utils import ensure_dir, read_jsonl, write_jsonl, write_json, l2_normalize

    def parse_dtype(name: str):
        name = name.lower()
        if name in ['bf16','bfloat16']: return torch.bfloat16
        if name in ['fp16','float16']: return torch.float16
        if name in ['fp32','float32']: return torch.float32
        raise ValueError(name)

    def parse_layers(s: str):
        return [int(x.strip()) for x in s.split(',') if x.strip()]

    def read_templates(path: str|None):
        if not path:
            return ['{text}']
        lines=[]
        with open(path,'r',encoding='utf-8') as f:
            for line in f:
                line=line.strip()
                if line and not line.startswith('#'):
                    lines.append(line)
        return lines or ['{text}']

    def pool_hidden(hs, input_ids, attention_mask, tokenizer, pooling: str, include_special: bool=False):
        # hs: [B,L,D]
        mask = attention_mask.bool().clone()
        if not include_special:
            special=set(tokenizer.all_special_ids or [])
            if special:
                special_mask=torch.zeros_like(mask)
                for sid in special:
                    special_mask |= input_ids.eq(sid)
                mask &= ~special_mask
        if pooling == 'mean':
            m=mask.unsqueeze(-1).to(hs.dtype)
            return (hs*m).sum(1) / m.sum(1).clamp_min(1.0)
        if pooling == 'last':
            lengths=attention_mask.sum(1).long().clamp_min(1)-1
            return hs[torch.arange(hs.shape[0], device=hs.device), lengths]
        if pooling == 'eos_or_last':
            # Llama usually has eos token only when provided; fallback to last nonpad.
            eos = tokenizer.eos_token_id
            out=[]
            for b in range(hs.shape[0]):
                idx=(input_ids[b] == eos).nonzero(as_tuple=False).flatten()
                if len(idx)>0:
                    j=idx[-1].item()
                else:
                    j=int(attention_mask[b].sum().item())-1
                out.append(hs[b,j])
            return torch.stack(out,0)
        raise ValueError(pooling)

    @torch.inference_mode()
    def encode(model, tokenizer, texts: List[str], layers: List[int], batch_size: int, max_length: int, pooling: str, include_special: bool):
        device = next(iter(model.parameters())).device
        feats = {l: [] for l in layers}
        for start in tqdm(range(0,len(texts),batch_size), desc='encode'):
            batch=texts[start:start+batch_size]
            tok=tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_length, add_special_tokens=True)
            tok={k:v.to(device) for k,v in tok.items()}
            out=model(**tok, output_hidden_states=True, use_cache=False, return_dict=True)
            n_layers=len(out.hidden_states)
            for l in layers:
                li = l if l >= 0 else n_layers + l
                if not (0 <= li < n_layers):
                    raise ValueError(f'Layer {l} resolved to {li}, available 0..{n_layers-1}')
                h=out.hidden_states[li]
                f=pool_hidden(h, tok['input_ids'], tok['attention_mask'], tokenizer, pooling=pooling, include_special=include_special)
                f=torch.nn.functional.normalize(f.float(), dim=-1)
                feats[l].append(f.cpu().numpy())
        return {l: np.concatenate(v,0).astype(np.float32) for l,v in feats.items()}

    def main():
        ap=argparse.ArgumentParser(description='HF Llama/Llama3 feature extraction for T1/T2 semantic fields.')
        ap.add_argument('--model-dir', required=True)
        ap.add_argument('--input-jsonl', required=True)
        ap.add_argument('--output-dir', required=True)
        ap.add_argument('--text-field', default='encode_text')
        ap.add_argument('--fallback-field', default='phrase')
        ap.add_argument('--templates-file', default=None, help='If set, expand each phrase with these templates. Use {text}.')
        ap.add_argument('--aggregate-templates', action='store_true', help='Average template variants back to one feature per original phrase.')
        ap.add_argument('--max-records', type=int, default=None)
        ap.add_argument('--batch-size', type=int, default=16)
        ap.add_argument('--max-length', type=int, default=96)
        ap.add_argument('--layers', default='-1', help='Comma separated hidden-state layers, e.g. 16,24,-1')
        ap.add_argument('--pooling', choices=['mean','last','eos_or_last'], default='mean')
        ap.add_argument('--include-special', action='store_true')
        ap.add_argument('--torch-dtype', default='bf16')
        ap.add_argument('--device-map', default='auto')
        ap.add_argument('--local-files-only', action='store_true')
        ap.add_argument('--trust-remote-code', action='store_true')
        args=ap.parse_args()
        out_dir=ensure_dir(args.output_dir)
        base_rows=read_jsonl(args.input_jsonl, max_records=args.max_records)
        templates=read_templates(args.templates_file)
        rows=[]; texts=[]; base_indices=[]
        for i,r in enumerate(base_rows):
            text=str(r.get(args.text_field) or r.get(args.fallback_field) or '').strip()
            if not text: continue
            for ti,tpl in enumerate(templates):
                rr=dict(r)
                if 'node_id' not in rr: rr['node_id']=f'text_{i:06d}'
                enc=tpl.format(text=text)
                rr['base_node_id']=rr['node_id']
                rr['template_id']=ti
                rr['template_text']=tpl
                rr['encode_text']=enc
                rows.append(rr); texts.append(enc); base_indices.append(i)
        dtype=parse_dtype(args.torch_dtype)
        tokenizer=AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only, trust_remote_code=args.trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token=tokenizer.eos_token
        model=AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype, device_map=args.device_map, local_files_only=args.local_files_only, trust_remote_code=args.trust_remote_code)
        model.eval()
        layers=parse_layers(args.layers)
        feats_by_layer=encode(model, tokenizer, texts, layers, args.batch_size, args.max_length, args.pooling, args.include_special)
        write_jsonl(out_dir/'text_metadata_expanded.jsonl', rows)
        # Save expanded features for every layer.
        ids=np.array([r['base_node_id']+f'::tpl{r["template_id"]}' for r in rows])
        for l, feats in feats_by_layer.items():
            feats=l2_normalize(feats).astype(np.float16)
            suffix=str(l).replace('-','m')
            np.savez_compressed(out_dir/f'text_features_layer_{suffix}.expanded.fp16.npz', features=feats, ids=ids)
        if args.aggregate_templates:
            # Average template variants per base phrase for each layer.
            n_base=len(base_rows)
            for l, feats in feats_by_layer.items():
                D=feats.shape[1]
                agg=np.zeros((n_base,D), dtype=np.float32); counts=np.zeros(n_base, dtype=np.float32)
                for row_i, base_i in enumerate(base_indices):
                    agg[base_i] += feats[row_i]; counts[base_i]+=1
                keep=counts>0
                agg=agg[keep]/counts[keep,None]
                agg=l2_normalize(agg).astype(np.float16)
                meta=[dict(r) for i,r in enumerate(base_rows) if i < len(keep) and keep[i]]
                for i,r in enumerate(meta):
                    if 'node_id' not in r: r['node_id']=f'text_{i:06d}'
                suffix=str(l).replace('-','m')
                np.savez_compressed(out_dir/f'text_features_layer_{suffix}.agg.fp16.npz', features=agg, ids=np.array([r.get('node_id',f'text_{i:06d}') for i,r in enumerate(meta)]))
                write_jsonl(out_dir/f'text_metadata_layer_{suffix}.agg.jsonl', meta)
        write_json(out_dir/'manifest.json', {'input_jsonl':args.input_jsonl,'model_dir':args.model_dir,'num_base_records':len(base_rows),'num_expanded_records':len(rows),'layers':layers,'pooling':args.pooling,'templates_file':args.templates_file,'aggregate_templates':args.aggregate_templates,'max_length':args.max_length})
        print(f'[OK] wrote features to {out_dir}')
    if __name__=='__main__': main()
