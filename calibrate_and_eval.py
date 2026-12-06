"""Calibrate PHOTON-Plug FP32 adapter on a frozen CausalLM and benchmark vs Full KV & Window-only."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from photon_plug import PhotonPlug


FALLBACK_TEXTS = [
    'The municipal water board reviewed quarterly reservoir levels across the northern watershed. '
    'Engineers noted that seasonal snowmelt arrived eleven days earlier than the thirty-year median, '
    'prompting routine adjustments to spillway gate schedules and downstream turbine maintenance windows.',
    'Archival cataloging of nineteenth-century maritime ledgers continued throughout the autumn term. '
    'Volunteers transcribed cargo manifests detailing timber shipments, salt barrels, and coastal lighthouse '
    'supply runs between regional ports along the eastern peninsula.',
    'During the annual botanical survey, field teams documented gradual shifts in alpine meadow flowering '
    'dates across four elevation bands. Soil moisture sensors installed last spring provided continuous '
    'hourly logs with minimal battery drift despite subzero overnight temperatures.',
]


def build_chunks(tok, seq_len: int = 512, max_chunks: int = 120):
    """Build contiguous token chunks from local corpus or standalone fallback."""
    root = Path(__file__).resolve().parents[1]
    texts = []
    emo_path = root / 'emotion-ablation' / 'emotion_texts.jsonl'
    if emo_path.exists():
        for line in open(emo_path, encoding='utf-8'):
            if line.strip():
                texts.append(json.loads(line)['text'])
    gsm_path = root / 'emotion-ablation' / 'gsm8k_test200.json'
    if gsm_path.exists():
        for row in json.load(open(gsm_path, encoding='utf-8')):
            texts.append(row['q'] + '\n' + row.get('a', ''))
    if not texts:
        texts = FALLBACK_TEXTS * 200

    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    all_ids = []
    for t in texts:
        all_ids.extend(tok.encode(t, add_special_tokens=False))
        all_ids.append(eos)

    chunks = []
    for i in range(0, len(all_ids) - seq_len, seq_len):
        chunks.append(torch.tensor(all_ids[i:i + seq_len], dtype=torch.long))
        if len(chunks) >= max_chunks:
            break
    return chunks


def clone_cache(past: DynamicCache) -> DynamicCache:
    c = DynamicCache()
    for i in range(len(past)):
        c.update(past.layers[i].keys.clone(), past.layers[i].values.clone(), i)
    return c


def slice_window_cache(past: DynamicCache, keep_tail: int, keep_sink: int = 0) -> DynamicCache:
    c = DynamicCache()
    for i in range(len(past)):
        k = past.layers[i].keys
        v = past.layers[i].values
        if keep_sink > 0:
            k_out = torch.cat([k[:, :, :keep_sink, :], k[:, :, -keep_tail:, :]], dim=2)
            v_out = torch.cat([v[:, :, :keep_sink, :], v[:, :, -keep_tail:, :]], dim=2)
        else:
            k_out = k[:, :, -keep_tail:, :].clone()
            v_out = v[:, :, -keep_tail:, :].clone()
        c.update(k_out, v_out, i)
    return c


def forward_with_cache(model, suffix_ids: torch.Tensor, cache: DynamicCache, prefix_len: int):
    B, S = suffix_ids.shape
    device = suffix_ids.device
    kv_len = cache.layers[0].keys.shape[2]
    pos_ids = torch.arange(prefix_len, prefix_len + S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
    attn_mask = torch.ones((B, kv_len + S), dtype=torch.long, device=device)
    # Note: transformers 5.x mutates past_key_values in-place during forward even when use_cache=False,
    # so callers must pass a fresh/cloned cache if they intend to reuse it.
    return model(
        input_ids=suffix_ids,
        past_key_values=cache,
        position_ids=pos_ids,
        attention_mask=attn_mask,
        use_cache=False,
    ).logits


@torch.no_grad()
def evaluate_all(model, plug: PhotonPlug, val_chunks, prefix_len: int, keep_tail: int, device: str):
    metrics = {
        k: {'nll': 0.0, 'kl': 0.0, 'agree': 0, 'toks': 0}
        for k in ('full_kv', 'window_only', 'sink4_window', 'photon')
    }
    kv_stats = None

    for seq in val_chunks:
        seq = seq.unsqueeze(0).to(device)
        pre = seq[:, :prefix_len]
        suf = seq[:, prefix_len:]
        targets = suf[:, 1:]

        pre_out = model(input_ids=pre, use_cache=True)
        base_cache = pre_out.past_key_values
        assert base_cache.layers[0].keys.shape[2] == prefix_len

        # 1. Full KV (teacher) - use clone so base_cache is never mutated
        t_logits = forward_with_cache(model, suf, clone_cache(base_cache), prefix_len)[:, :-1, :].float()
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_p = t_logp.exp()
        t_pred = t_logits.argmax(dim=-1)

        n_tok = targets.numel()
        metrics['full_kv']['nll'] += F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['full_kv']['agree'] += n_tok
        metrics['full_kv']['toks'] += n_tok

        # 2. Window-only (drop older prefix)
        win_cache = slice_window_cache(base_cache, keep_tail, keep_sink=0)
        w_logits = forward_with_cache(model, suf, win_cache, prefix_len)[:, :-1, :].float()
        w_logp = F.log_softmax(w_logits, dim=-1)
        metrics['window_only']['nll'] += F.cross_entropy(w_logits.reshape(-1, w_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['window_only']['kl'] += (t_p * (t_logp - w_logp)).sum(dim=-1).sum().item()
        metrics['window_only']['agree'] += (w_logits.argmax(dim=-1) == t_pred).sum().item()
        metrics['window_only']['toks'] += n_tok

        # 3. Sink4 + Window (StreamingLLM-style baseline without compression)
        sink_cache = slice_window_cache(base_cache, keep_tail, keep_sink=4)
        s_logits = forward_with_cache(model, suf, sink_cache, prefix_len)[:, :-1, :].float()
        s_logp = F.log_softmax(s_logits, dim=-1)
        metrics['sink4_window']['nll'] += F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['sink4_window']['kl'] += (t_p * (t_logp - s_logp)).sum(dim=-1).sum().item()
        metrics['sink4_window']['agree'] += (s_logits.argmax(dim=-1) == t_pred).sum().item()
        metrics['sink4_window']['toks'] += n_tok

        # 4. PHOTON-Plug (raw sink + 1/16 compressed middle + raw tail)
        assert base_cache.layers[0].keys.shape[2] == prefix_len
        ph_cache, _, stats = plug.compress_cache(base_cache, keep_tail=keep_tail, keep_sink=plug.cfg.keep_sink)
        assert stats['orig_tokens'] == prefix_len
        kv_stats = stats
        p_logits = forward_with_cache(model, suf, ph_cache, prefix_len)[:, :-1, :].float()
        p_logp = F.log_softmax(p_logits, dim=-1)
        metrics['photon']['nll'] += F.cross_entropy(p_logits.reshape(-1, p_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['photon']['kl'] += (t_p * (t_logp - p_logp)).sum(dim=-1).sum().item()
        metrics['photon']['agree'] += (p_logits.argmax(dim=-1) == t_pred).sum().item()
        metrics['photon']['toks'] += n_tok

    summary = {}
    for k, m in metrics.items():
        n = m['toks']
        summary[k] = {
            'ppl': round(math.exp(m['nll'] / n), 3),
            'kl_to_full': round(m['kl'] / n, 4),
            'top1_agree': round(m['agree'] / n, 4),
        }
    return summary, kv_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='distilbert/distilgpt2')
    ap.add_argument('--seq-len', type=int, default=512)
    ap.add_argument('--prefix-len', type=int, default=384)
    ap.add_argument('--keep-tail', type=int, default=32)
    ap.add_argument('--keep-sink', type=int, default=4)
    ap.add_argument('--c1', type=int, default=4)
    ap.add_argument('--c2', type=int, default=4)
    ap.add_argument('--r-expand', type=int, default=1)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--alpha-rec', type=float, default=0.3)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    print(f'Loading {args.model} on {args.device}...', flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    chunks = build_chunks(tok, seq_len=args.seq_len, max_chunks=120)
    n_val = max(10, len(chunks) // 5)
    train_chunks, val_chunks = chunks[:-n_val], chunks[-n_val:]
    print(f'Corpus chunks: train={len(train_chunks)}, val={len(val_chunks)} (seq={args.seq_len}, pre={args.prefix_len}, tail={args.keep_tail})', flush=True)

    plug = PhotonPlug.from_model_config(
        model.config, c1=args.c1, c2=args.c2, r_expand=args.r_expand,
        local_window=args.keep_tail, keep_sink=args.keep_sink,
    ).to(args.device)
    n_base = sum(p.numel() for p in model.parameters())
    n_plug = sum(p.numel() for p in plug.parameters())
    print(f'Params: base={n_base:,} (frozen), photon_plug={n_plug:,} ({100*n_plug/n_base:.2f}%, {n_plug*4/1e6:.2f} MB FP32)', flush=True)

    # Pre-calibration evaluation
    pre_eval, kv_stats = evaluate_all(model, plug, val_chunks, args.prefix_len, args.keep_tail, args.device)
    print(f'KV stats: {kv_stats} (reduction={100*(1 - kv_stats["total_kv_slots"]/kv_stats["orig_tokens"]):.1f}%)', flush=True)
    print('Before calibration:', json.dumps(pre_eval), flush=True)

    # Calibrate FP32 adapter via KL distillation + recursive reconstruction loss
    opt = torch.optim.AdamW(plug.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    plug.train()
    for step in range(1, args.steps + 1):
        seq = train_chunks[(step - 1) % len(train_chunks)].unsqueeze(0).to(args.device)
        pre = seq[:, :args.prefix_len]
        suf = seq[:, args.prefix_len:]

        with torch.no_grad():
            base_cache = model(input_ids=pre, use_cache=True).past_key_values
            assert base_cache.layers[0].keys.shape[2] == args.prefix_len
            t_logits = forward_with_cache(model, suf, clone_cache(base_cache), args.prefix_len)[:, :-1, :].float()
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_p = t_logp.exp()

        ph_cache, rec_loss, _ = plug.compress_cache(base_cache, keep_tail=args.keep_tail, keep_sink=args.keep_sink)
        p_logits = forward_with_cache(model, suf, ph_cache, args.prefix_len)[:, :-1, :].float()
        p_logp = F.log_softmax(p_logits, dim=-1)
        kl_loss = (t_p * (t_logp - p_logp)).sum(dim=-1).mean()
        loss = kl_loss + args.alpha_rec * rec_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(plug.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 40 == 0 or step == args.steps:
            print(f'step {step:3d}/{args.steps} | kl={kl_loss.item():.4f} rec={rec_loss.item():.4f} ({time.time()-t0:.1f}s)', flush=True)

    plug.eval()
    post_eval, _ = evaluate_all(model, plug, val_chunks, args.prefix_len, args.keep_tail, args.device)
    print('After  calibration:', json.dumps(post_eval), flush=True)

    out_dir = Path(__file__).resolve().parent
    adapter_path = out_dir / 'photon_plug_distilgpt2.safetensors'
    plug.save_adapter(adapter_path)
    report = {
        'args': vars(args),
        'n_base_params': n_base,
        'n_plug_params': n_plug,
        'adapter_bytes': adapter_path.stat().st_size,
        'kv_stats': kv_stats,
        'before': pre_eval,
        'after': post_eval,
        'train_sec': round(time.time() - t0, 2),
    }
    (out_dir / 'benchmark_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved {adapter_path.name} ({adapter_path.stat().st_size:,} bytes) and benchmark_report.json', flush=True)


if __name__ == '__main__':
    main()
