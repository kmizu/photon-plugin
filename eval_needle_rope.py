"""RoPE + GQA long-context calibration and Needle-in-a-Haystack benchmark for PHOTON-Plug.

Tests:
1. Held-out long-context PPL & KL vs Full KV and Sink4+Window.
2. Needle-in-a-Haystack (passkey placed at 10%, 35%, 60%, 85% depths — outside local raw window)
   comparing Full KV, Sink4+Window, PHOTON-Plug (zero-shot), and PHOTON-Plug (calibrated).

Base model weights stay 100% frozen (supports 4-bit NF4 or BF16).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from photon_plug import PhotonPlug, make_like_cache, set_layer_kv, streaming_generate_photon


NEEDLES = [
    ('MAPLE-SEVEN', 'archive access label'),
    ('COBALT-492', 'vault override code'),
    ('AMBER-KITE', 'emergency relay token'),
    ('CEDAR-815', 'harbor clearance key'),
    ('QUARTZ-309', 'telemetry unlock phrase'),
    ('SILVER-641', 'backup dispatch tag'),
]

FILLER_PARAGRAPHS = [
    'The municipal water board reviewed quarterly reservoir levels across the northern watershed. '
    'Engineers noted that seasonal snowmelt arrived eleven days earlier than the thirty-year median, '
    'prompting routine adjustments to spillway gate schedules and downstream turbine maintenance windows.',
    'Archival cataloging of nineteenth-century maritime ledgers continued throughout the autumn term. '
    'Volunteers transcribed cargo manifests detailing timber shipments, salt barrels, and coastal lighthouse '
    'supply runs between regional ports along the eastern peninsula.',
    'During the annual botanical survey, field teams documented gradual shifts in alpine meadow flowering '
    'dates across four elevation bands. Soil moisture sensors installed last spring provided continuous '
    'hourly logs with minimal battery drift despite subzero overnight temperatures.',
    'Regional rail operators published updated timetable simulations for the freight corridor connecting '
    'the inland logistics hub to the southern container terminal. Signal spacing revisions are projected '
    'to reduce siding wait times during peak harvest weeks without altering passenger priority rules.',
    'The observatory instrumentation group completed optical alignment checks on the secondary spectrograph. '
    'Calibration lamps confirmed stable wavelength dispersion across the red channel, allowing scheduled '
    'exoplanet transit observations to resume ahead of the winter solstice.',
]


def load_model(model_id: str, load_4bit: bool, device: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if load_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={'': 0},
            quantization_config=quant,
            low_cpu_mem_usage=True,
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={'': 0} if device == 'cuda' else None,
            low_cpu_mem_usage=True,
        ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def clone_cache(past: DynamicCache) -> DynamicCache:
    c = make_like_cache(past)
    for i in range(len(past)):
        lay = past.layers[i]
        set_layer_kv(c, i, lay.keys.clone(), lay.values.clone(), src_layer=lay)
    return c


def slice_window_cache(past: DynamicCache, keep_tail: int, keep_sink: int = 4, target_layers=None) -> DynamicCache:
    active = set(range(len(past))) if target_layers is None else set(target_layers)
    c = make_like_cache(past)
    for i in range(len(past)):
        lay = past.layers[i]
        k = lay.keys
        v = lay.values
        if i not in active or k.shape[2] <= keep_sink + keep_tail:
            set_layer_kv(c, i, k.clone(), v.clone(), src_layer=lay)
        else:
            k_out = torch.cat([k[:, :, :keep_sink, :], k[:, :, -keep_tail:, :]], dim=2)
            v_out = torch.cat([v[:, :, :keep_sink, :], v[:, :, -keep_tail:, :]], dim=2)
            set_layer_kv(c, i, k_out, v_out)
    return c


def forward_with_cache(model, suffix_ids: torch.Tensor, cache: DynamicCache, prefix_len: int, first_active: int = 0):
    B, S = suffix_ids.shape
    device = suffix_ids.device
    pos_ids = torch.arange(prefix_len, prefix_len + S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
    # Omit attention_mask (no padding at B=1) so hybrid sliding+full caches build per-layer masks cleanly!
    return model(
        input_ids=suffix_ids,
        past_key_values=cache,
        position_ids=pos_ids,
        use_cache=False,
    ).logits


def build_chunks(tok, seq_len: int = 1024, max_chunks: int = 80, corpus_path: str = ''):
    texts = []
    if corpus_path:
        p = Path(corpus_path)
        if p.suffix == '.jsonl':
            for line in open(p, encoding='utf-8'):
                if line.strip():
                    obj = json.loads(line)
                    texts.append(obj.get('text') or obj.get('content') or str(obj))
        else:
            texts.append(p.read_text(encoding='utf-8'))
    else:
        root = Path(__file__).resolve().parents[1]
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
        # Standalone fallback corpus so anyone can run calibration out of the box
        rng = random.Random(0)
        texts = [
            '\n\n'.join(rng.choices(FILLER_PARAGRAPHS, k=16))
            for _ in range(max_chunks * 2)
        ]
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


def build_needle_prompt(tok, target_tokens: int, depth: float, code: str, label: str, seed: int) -> str:
    rng = random.Random(seed)
    needle_sentence = f'IMPORTANT RECORD: The {label} is {code}. Remember {code} exactly.'
    paras = []
    while len(tok.encode('\n\n'.join(paras), add_special_tokens=False)) < target_tokens - 120:
        paras.append(rng.choice(FILLER_PARAGRAPHS))
    idx = max(1, min(len(paras) - 2, int(len(paras) * depth)))
    paras.insert(idx, needle_sentence)
    body = '\n\n'.join(paras)
    user_msg = (
        f'Read the following archive carefully:\n\n{body}\n\n'
        f'Question: What is the {label} mentioned in the archive? Reply with ONLY the exact code.'
    )
    if hasattr(tok, 'apply_chat_template') and tok.chat_template:
        try:
            return tok.apply_chat_template(
                [{'role': 'user', 'content': user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{'role': 'user', 'content': user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_msg + '\nAnswer:'


@torch.no_grad()
def greedy_from_cache(model, tok, prompt_ids: torch.Tensor, cache: DynamicCache, first_active: int, max_new: int = 20) -> str:
    device = prompt_ids.device
    B, T_prompt = prompt_ids.shape
    # Need first logit from last prompt token — pass last token against cache of prefix[:-1]
    # Caller passes cache already containing all T_prompt tokens + initial next_token!
    raise NotImplementedError


@torch.no_grad()
def build_hier_restored_cache(
    model,
    plug: PhotonPlug,
    base_cache: DynamicCache,
    q_ids: torch.Tensor,
    T_pre: int,
    keep_tail: int,
    keep_sink: int,
    top_k_blocks: int = 4,
) -> tuple[DynamicCache, int, list[int]]:
    """PHOTON-style 2-stage hierarchical retrieval + on-demand chunk restoration:
    1. Compress prefix middle into 1/16 coarse slots via PHOTON-Plug.
    2. Score each coarse block against the question using cosine similarity of compressed keys
       vs question keys (O(T/16) coarse scan across active layers).
    3. Dynamically restore only the top-k highest-scoring 16-token blocks to raw KV,
       keeping all other blocks at 1/16 compression!
    """
    first_active = plug.cfg.active_layers[0]
    block = plug.cfg.chunk_total
    T = base_cache.layers[first_active].keys.shape[2]
    actual_sink = min(keep_sink, T)
    compressible = max(0, T - actual_sink - keep_tail)
    n_blocks = compressible // block
    cut_end = actual_sink + n_blocks * block

    if n_blocks == 0:
        return clone_cache(base_cache), T, []

    # Step 1: Compress prefix to 1/16
    comp_cache, _, _ = plug.compress_cache(base_cache, keep_tail=keep_tail, keep_sink=keep_sink)

    # Step 2: Run question tokens once with compressed cache to get question-side KV states
    # (in a real runtime, we use question Q against coarse K directly; here we score coarse K
    # against question K/V representations across middle-to-late layers for zero-overhead routing)
    B, S_q = q_ids.shape
    device = q_ids.device
    comp_len = comp_cache.layers[first_active].keys.shape[2]
    pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=device).unsqueeze(0)
    probe_cache = clone_cache(comp_cache)
    _ = model(input_ids=q_ids, past_key_values=probe_cache, position_ids=pos_q, use_cache=True)

    # Score each coarse block using RoPE-free Values (avoids distance bias from RoPE rotation angles!)
    block_scores = torch.zeros(n_blocks, device=device, dtype=torch.float32)
    r = plug.cfg.r_expand
    for i in plug.cfg.active_layers:
        v_coarse = comp_cache.layers[i].values[0, :, actual_sink:actual_sink + n_blocks * r, :].float()
        v_coarse = v_coarse.view(-1, n_blocks, r, v_coarse.shape[-1]).mean(dim=2)  # [H, n_blocks, D]
        v_q = probe_cache.layers[i].values[0, :, comp_len:, :].float()  # [H, S_q, D]
        vc_n = F.normalize(v_coarse, dim=-1)
        vq_n = F.normalize(v_q, dim=-1)
        sim = torch.einsum('hbd,hqd->hbq', vc_n, vq_n).max(dim=-1).values.mean(dim=0)  # [n_blocks]
        block_scores += sim

    # Pick top peaks and expand each by +1 neighbor block (covers needle split across 16-tok chunk boundary!)
    n_peaks = max(1, top_k_blocks // 2)
    peaks = torch.topk(block_scores, min(n_peaks, n_blocks)).indices.tolist()
    top_set = set()
    for p in peaks:
        top_set.add(p)
        if p + 1 < n_blocks:
            top_set.add(p + 1)
    for b in torch.argsort(block_scores, descending=True).tolist():
        if len(top_set) >= min(top_k_blocks, n_blocks):
            break
        top_set.add(b)
    top_idx = sorted(top_set)

    # Step 3: Assemble hybrid cache: [sink | (raw if b in top_set else coarse) for b in 0..n_blocks-1 | raw tail]
    restored = make_like_cache(base_cache)
    for i in range(plug.cfg.n_layers):
        src_lay = base_cache.layers[i]
        if i not in plug.active_set:
            set_layer_kv(restored, i, src_lay.keys.clone(), src_lay.values.clone(), src_layer=src_lay)
            continue
        k_raw = src_lay.keys
        v_raw = src_lay.values
        k_comp = comp_cache.layers[i].keys
        v_comp = comp_cache.layers[i].values

        k_parts = [k_raw[:, :, :actual_sink, :]] if actual_sink > 0 else []
        v_parts = [v_raw[:, :, :actual_sink, :]] if actual_sink > 0 else []
        for b in range(n_blocks):
            if b in top_set:
                s0 = actual_sink + b * block
                k_parts.append(k_raw[:, :, s0:s0 + block, :])
                v_parts.append(v_raw[:, :, s0:s0 + block, :])
            else:
                c0 = actual_sink + b * r
                k_parts.append(k_comp[:, :, c0:c0 + r, :])
                v_parts.append(v_comp[:, :, c0:c0 + r, :])
        if cut_end < T:
            k_parts.append(k_raw[:, :, cut_end:, :])
            v_parts.append(v_raw[:, :, cut_end:, :])
        set_layer_kv(restored, i, torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2))

    return restored, restored.layers[first_active].keys.shape[2], top_idx


@torch.no_grad()
def run_needle_case(model, tok, plug: PhotonPlug, prompt_text: str, code: str, keep_tail: int, keep_sink: int, mode: str) -> dict:
    device = next(model.parameters()).device
    ids = tok(prompt_text, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    T = ids.shape[1]
    first_active = plug.cfg.active_layers[0]

    q_tail = 24
    pre_ids = ids[:, :-q_tail]
    q_ids = ids[:, -q_tail:]
    T_pre = pre_ids.shape[1]

    pre_out = model(input_ids=pre_ids, use_cache=True)
    base_cache = pre_out.past_key_values

    if mode == 'full_kv':
        cache = clone_cache(base_cache)
        kv_slots = T_pre
    elif mode == 'sink4_window':
        cache = slice_window_cache(base_cache, keep_tail=keep_tail, keep_sink=keep_sink, target_layers=plug.cfg.target_layers)
        kv_slots = cache.layers[first_active].keys.shape[2]
    elif mode == 'photon':
        cache, _, stats = plug.compress_cache(base_cache, keep_tail=keep_tail, keep_sink=keep_sink)
        kv_slots = stats['total_kv_slots']
    elif mode == 'photon_restore':
        cache, kv_slots, _ = build_hier_restored_cache(
            model, plug, base_cache, q_ids, T_pre, keep_tail=keep_tail, keep_sink=keep_sink, top_k_blocks=6
        )
    else:
        raise ValueError(mode)

    # Feed the question tokens through the (possibly compressed) cache
    pos_q = torch.arange(T_pre, T, dtype=torch.long, device=device).unsqueeze(0)
    q_out = model(input_ids=q_ids, past_key_values=cache, position_ids=pos_q, use_cache=True)
    cache = q_out.past_key_values
    next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
    gen = [next_tok]
    cur_pos = T

    for _ in range(19):
        if tok.eos_token_id is not None and next_tok.item() == tok.eos_token_id:
            break
        step_out = model(
            input_ids=next_tok,
            past_key_values=cache,
            position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
            use_cache=True,
        )
        cache = step_out.past_key_values
        next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
        gen.append(next_tok)
        cur_pos += 1

    text = tok.decode(torch.cat(gen, dim=1)[0], skip_special_tokens=True).strip()
    hit = code in text
    return {'prompt_tokens': T, 'pre_kv_slots': kv_slots, 'hit': hit, 'output': text[:80]}


@torch.no_grad()
def evaluate_ppl(model, plug: PhotonPlug, val_chunks, prefix_len: int, keep_tail: int, keep_sink: int, device: str):
    first_active = plug.cfg.active_layers[0]
    metrics = {k: {'nll': 0.0, 'kl': 0.0, 'agree': 0, 'toks': 0} for k in ('full_kv', 'sink4_window', 'photon')}
    kv_stats = None
    for seq in val_chunks:
        seq = seq.unsqueeze(0).to(device)
        pre, suf = seq[:, :prefix_len], seq[:, prefix_len:]
        targets = suf[:, 1:]
        base_cache = model(input_ids=pre, use_cache=True).past_key_values
        assert base_cache.layers[first_active].keys.shape[2] == prefix_len

        t_logits = forward_with_cache(model, suf, clone_cache(base_cache), prefix_len, first_active)[:, :-1, :].float()
        t_logp = F.log_softmax(t_logits, dim=-1)
        t_p = t_logp.exp()
        t_pred = t_logits.argmax(dim=-1)
        n_tok = targets.numel()
        metrics['full_kv']['nll'] += F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['full_kv']['agree'] += n_tok
        metrics['full_kv']['toks'] += n_tok

        s_cache = slice_window_cache(base_cache, keep_tail, keep_sink, plug.cfg.target_layers)
        s_logits = forward_with_cache(model, suf, s_cache, prefix_len, first_active)[:, :-1, :].float()
        s_logp = F.log_softmax(s_logits, dim=-1)
        metrics['sink4_window']['nll'] += F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['sink4_window']['kl'] += (t_p * (t_logp - s_logp)).sum(dim=-1).sum().item()
        metrics['sink4_window']['agree'] += (s_logits.argmax(dim=-1) == t_pred).sum().item()
        metrics['sink4_window']['toks'] += n_tok

        ph_cache, _, stats = plug.compress_cache(base_cache, keep_tail=keep_tail, keep_sink=keep_sink)
        kv_stats = stats
        p_logits = forward_with_cache(model, suf, ph_cache, prefix_len, first_active)[:, :-1, :].float()
        p_logp = F.log_softmax(p_logits, dim=-1)
        metrics['photon']['nll'] += F.cross_entropy(p_logits.reshape(-1, p_logits.size(-1)), targets.reshape(-1), reduction='sum').item()
        metrics['photon']['kl'] += (t_p * (t_logp - p_logp)).sum(dim=-1).sum().item()
        metrics['photon']['agree'] += (p_logits.argmax(dim=-1) == t_pred).sum().item()
        metrics['photon']['toks'] += n_tok

    out = {}
    for k, m in metrics.items():
        n = m['toks']
        out[k] = {
            'ppl': round(math.exp(m['nll'] / n), 3),
            'kl_to_full': round(m['kl'] / n, 4),
            'top1_agree': round(m['agree'] / n, 4),
        }
    return out, kv_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--load-4bit', action='store_true')
    ap.add_argument('--seq-len', type=int, default=1024)
    ap.add_argument('--prefix-len', type=int, default=768)
    ap.add_argument('--keep-tail', type=int, default=64)
    ap.add_argument('--keep-sink', type=int, default=4)
    ap.add_argument('--needle-tokens', type=int, default=2048)
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--alpha-rec', type=float, default=0.3)
    ap.add_argument('--tag', default='qwen25_1.5b')
    ap.add_argument('--adapter', default='', help='Load pre-calibrated adapter safetensors and skip training')
    ap.add_argument('--wait-gpu-mib', type=int, default=0, help='If >0, wait until nvidia-smi memory.used <= this MiB')
    args = ap.parse_args()

    if args.wait_gpu_mib > 0:
        import subprocess
        while True:
            used = int(subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']
            ).decode().split()[0])
            if used <= args.wait_gpu_mib:
                print(f'GPU ready ({used} MiB <= {args.wait_gpu_mib} MiB), starting...', flush=True)
                break
            time.sleep(20)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading {args.model} (4bit={args.load_4bit})...', flush=True)
    model, tok = load_model(args.model, args.load_4bit, device)
    if args.adapter:
        plug = PhotonPlug.load_adapter(args.adapter, device=device).eval()
        args.steps = 0
    else:
        plug = PhotonPlug.from_model_config(
            model.config, c1=4, c2=4, r_expand=1, local_window=args.keep_tail, keep_sink=args.keep_sink
        ).to(device)
    first_active = plug.cfg.active_layers[0]
    n_plug = sum(p.numel() for p in plug.parameters())
    print(f'PHOTON-Plug cfg={plug.cfg} | adapter={n_plug:,} params ({n_plug*4/1e6:.2f} MB FP32)', flush=True)

    chunks = build_chunks(tok, seq_len=args.seq_len, max_chunks=60)
    n_val = max(8, len(chunks) // 5)
    train_chunks, val_chunks = chunks[:-n_val], chunks[-n_val:]
    print(f'Chunks: train={len(train_chunks)}, val={len(val_chunks)}', flush=True)

    # Pre-calibration PPL & Needle
    pre_ppl, kv_stats = evaluate_ppl(model, plug, val_chunks, args.prefix_len, args.keep_tail, args.keep_sink, device)
    print(f'KV stats: {kv_stats}', flush=True)
    print('PPL before calibration:', json.dumps(pre_ppl), flush=True)

    depths = [0.10, 0.35, 0.60, 0.85]
    needle_prompts = []
    for idx, depth in enumerate(depths):
        code, label = NEEDLES[idx % len(NEEDLES)]
        p_text = build_needle_prompt(tok, args.needle_tokens, depth, code, label, seed=100 + idx)
        needle_prompts.append((depth, code, label, p_text))

    def eval_needles(modes):
        res = {m: [] for m in modes}
        for depth, code, label, p_text in needle_prompts:
            for m in modes:
                r = run_needle_case(model, tok, plug, p_text, code, args.keep_tail, args.keep_sink, m)
                r['depth'] = depth
                r['code'] = code
                res[m].append(r)
        return res

    pre_needle = eval_needles(['full_kv', 'sink4_window', 'photon', 'photon_restore'])
    for m, rows in pre_needle.items():
        hits = sum(r['hit'] for r in rows)
        print(f'[Before] Needle {m:14s}: {hits}/{len(rows)} | slots={rows[0]["pre_kv_slots"]}/{rows[0]["prompt_tokens"]} | outs={[r["output"][:24] for r in rows]}', flush=True)

    # Calibrate on generic text chunks ONLY (no needle data in training!)
    opt = torch.optim.AdamW(plug.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_lambda(step_idx: int):
        if step_idx < args.warmup:
            return float(step_idx + 1) / max(1, args.warmup)
        prog = (step_idx - args.warmup) / max(1, args.steps - args.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    plug.train()
    for step in range(1, args.steps + 1):
        seq = train_chunks[(step - 1) % len(train_chunks)].unsqueeze(0).to(device)
        pre, suf = seq[:, :args.prefix_len], seq[:, args.prefix_len:]
        with torch.no_grad():
            base_cache = model(input_ids=pre, use_cache=True).past_key_values
            t_logits = forward_with_cache(model, suf, clone_cache(base_cache), args.prefix_len, first_active)[:, :-1, :].float()
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_p = t_logp.exp()

        ph_cache, rec_loss, _ = plug.compress_cache(base_cache, keep_tail=args.keep_tail, keep_sink=args.keep_sink)
        p_logits = forward_with_cache(model, suf, ph_cache, args.prefix_len, first_active)[:, :-1, :].float()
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
    post_ppl, _ = evaluate_ppl(model, plug, val_chunks, args.prefix_len, args.keep_tail, args.keep_sink, device)
    print('PPL after  calibration:', json.dumps(post_ppl), flush=True)

    post_needle = eval_needles(['photon', 'photon_restore'])
    for m, rows in post_needle.items():
        hits = sum(r['hit'] for r in rows)
        print(f'[After ] Needle {m:14s}: {hits}/{len(rows)} | slots={rows[0]["pre_kv_slots"]}/{rows[0]["prompt_tokens"]} | outs={[r["output"][:24] for r in rows]}', flush=True)

    out_dir = Path(__file__).resolve().parent
    adapter_path = out_dir / f'photon_plug_{args.tag}.safetensors'
    plug.save_adapter(adapter_path)
    report = {
        'args': vars(args),
        'n_plug_params': n_plug,
        'adapter_bytes': adapter_path.stat().st_size,
        'kv_stats': kv_stats,
        'ppl_before': pre_ppl,
        'ppl_after': post_ppl,
        'needle_before': pre_needle,
        'needle_after': post_needle,
        'train_sec': round(time.time() - t0, 2),
    }
    (out_dir / f'needle_report_{args.tag}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {adapter_path.name} and needle_report_{args.tag}.json', flush=True)


if __name__ == '__main__':
    main()
