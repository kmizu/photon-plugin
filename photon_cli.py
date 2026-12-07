"""Unified CLI for photon-plugin (v0.2): calibrate, export (safetensors), benchmark, and generate.

Examples:
  uv run photon-plugin calibrate --model unsloth/gemma-4-12b-it --steps 100 --out photon_gemma4.safetensors
  uv run photon-plugin export --model unsloth/gemma-4-12b-it --adapter photon_gemma4.safetensors --out ./gemma4-photon --bundle-weights
  uv run photon-plugin generate --model ./gemma4-photon --prompt "Explain PHOTON in 3 bullets."
  uv run photon-plugin benchmark --model ./gemma4-photon --lengths 1024,4096,16384,32768 --offload-dtype int8
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', message='.*past_key_values.*deprecated.*', category=FutureWarning)

import torch
import torch.nn.functional as F

from engine import GenerationStats, PhotonEngine, clone_cache, export_photon_model
from single_safetensors import export_single_safetensors
from eval_needle_rope import FILLER_PARAGRAPHS, NEEDLES, build_chunks, forward_with_cache, load_model
from photon_plug import PhotonPlug


def build_long_needle_prompt(engine: PhotonEngine, target_tokens: int, code: str, label: str, depth: float = 0.25, seed: int = 42) -> tuple[str, torch.Tensor]:
    rng = random.Random(seed)
    needle = f'IMPORTANT RECORD: The {label} is {code}. Remember {code} exactly.'
    sample_toks = [len(engine.tok.encode(p, add_special_tokens=False)) for p in FILLER_PARAGRAPHS]
    avg_p = max(1, sum(sample_toks) // len(sample_toks))
    n_paras = max(4, (target_tokens - 96) // avg_p)
    paras = [rng.choice(FILLER_PARAGRAPHS) for _ in range(n_paras)]
    idx = max(1, min(len(paras) - 2, int(len(paras) * depth)))
    paras.insert(idx, needle)
    body = '\n\n'.join(paras)
    user_msg = (
        f'Read the following archive carefully:\n\n{body}\n\n'
        f'Question: What is the {label} mentioned in the archive? Reply with ONLY the exact code.'
    )
    prompt = engine.format_chat(user_msg)
    ids = engine.tok(prompt, return_tensors='pt', add_special_tokens=False)['input_ids']
    return prompt, ids


def build_long_gen_prompt(engine: PhotonEngine, target_tokens: int, seed: int = 7) -> tuple[str, torch.Tensor]:
    rng = random.Random(seed)
    sample_toks = [len(engine.tok.encode(p, add_special_tokens=False)) for p in FILLER_PARAGRAPHS]
    avg_p = max(1, sum(sample_toks) // len(sample_toks))
    n_paras = max(4, (target_tokens - 96) // avg_p)
    body = '\n\n'.join(rng.choice(FILLER_PARAGRAPHS) for _ in range(n_paras))
    user_msg = (
        f'Read the following field reports:\n\n{body}\n\n'
        f'Write a detailed paragraph summarizing the main operational themes across water management, '
        f'rail logistics, botanical surveys, and observatory operations.'
    )
    prompt = engine.format_chat(user_msg)
    ids = engine.tok(prompt, return_tensors='pt', add_special_tokens=False)['input_ids']
    return prompt, ids


def cmd_calibrate(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    chunk_sizes = tuple(int(x) for x in args.chunk_sizes.split(','))
    print(f'Loading {args.model} (4bit={not args.no_4bit}) on {device}...', flush=True)
    model, tok = load_model(args.model, load_4bit=not args.no_4bit, device=device)
    plug = PhotonPlug.from_model_config(
        model.config,
        chunk_sizes=chunk_sizes,
        r_expand=args.r_expand,
        local_window=args.keep_tail,
        keep_sink=args.keep_sink,
        rank=args.rank,
    ).to(device)
    first_active = plug.cfg.active_layers[0]
    n_plug = sum(p.numel() for p in plug.parameters())
    bytes_per_param = 2 if args.save_dtype == 'bf16' else 4
    print(
        f'PHOTON-Plug cfg={plug.cfg} | adapter={n_plug:,} params '
        f'({n_plug*bytes_per_param/1e6:.2f} MB {args.save_dtype.upper()})',
        flush=True,
    )

    chunks = build_chunks(tok, seq_len=args.seq_len, max_chunks=60, corpus_path=args.corpus)
    train_chunks = chunks[:-max(6, len(chunks) // 5)]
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
        if step % 20 == 0 or step == args.steps:
            print(f'step {step:3d}/{args.steps} | kl={kl_loss.item():.4f} rec={rec_loss.item():.4f} ({time.time()-t0:.1f}s)', flush=True)

    out_path = Path(args.out)
    plug.save_adapter(out_path, save_dtype=args.save_dtype)
    print(f'Saved calibrated adapter to {out_path} ({out_path.stat().st_size:,} bytes, {args.save_dtype})', flush=True)


def cmd_export(args):
    if args.single_safetensors:
        res = export_single_safetensors(
            model_id_or_dir=args.model,
            adapter_path=args.adapter,
            out_dir=args.out,
            chunk_size=args.chunk_size,
            restore_blocks=args.restore_blocks,
            query_tail=args.query_tail,
            offload_dtype=args.offload_dtype,
        )
    else:
        res = export_photon_model(
            model_id_or_dir=args.model,
            adapter_path=args.adapter,
            out_dir=args.out,
            bundle_weights=args.bundle_weights,
            chunk_size=args.chunk_size,
            restore_blocks=args.restore_blocks,
            query_tail=args.query_tail,
            offload_dtype=args.offload_dtype,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_benchmark(args):
    engine = PhotonEngine.from_pretrained(
        model_id=args.model,
        adapter_path=args.adapter or None,
        load_4bit=not args.no_4bit,
        quant_backend=args.quant_backend,
        chunk_size=args.chunk_size,
        restore_blocks=args.restore_blocks,
        query_tail=args.query_tail,
        offload_dtype=args.offload_dtype,
        pyramid=not args.no_pyramid,
        pyramid_mid_blocks=args.pyramid_mid_blocks,
        use_static_cache=not args.no_static_cache,
        compile_decode=args.compile_decode,
    )
    lengths = [int(x) for x in args.lengths.split(',')]

    warm_ids = engine.tok(engine.format_chat('Say hi.'), return_tensors='pt', add_special_tokens=False)['input_ids']
    _, _ = engine.generate_baseline(warm_ids, max_new_tokens=8)

    results = {
        'model': args.model,
        'adapter': Path(args.adapter).name if args.adapter else '',
        'load_4bit': not args.no_4bit,
        'chunk_size': engine.chunk_size,
        'restore_blocks': engine.restore_blocks,
        'offload_dtype': engine.offload_dtype,
        'max_new_tokens': args.max_new,
        'plug_cfg': engine.plug.cfg.__dict__,
        'speed_benchmarks': [],
        'needle_benchmarks': [],
    }

    print(f'\n=== Speed & VRAM Benchmark ({args.model}, offload={engine.offload_dtype}, max_new={args.max_new}) ===', flush=True)
    for L in lengths:
        _, ids = build_long_gen_prompt(engine, L, seed=10 + L)
        actual_T = ids.shape[1]

        if args.baseline_max_len > 0 and L > args.baseline_max_len:
            b_text = ''
            b_stats = GenerationStats(
                mode='baseline', prompt_tokens=actual_T, generated_tokens=0,
                ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                peak_vram_mib=0.0, final_kv_slots=0, kv_reduction_pct=0.0, offload_dtype='none',
                status='skipped_vram_guard', error=f'L={L} > baseline_max_len={args.baseline_max_len}',
            )
        else:
            b_text, b_stats = engine.generate_baseline(ids, max_new_tokens=args.max_new)
        p_text, p_stats = engine.generate_photon(ids, max_new_tokens=args.max_new, use_restore=True)

        row = {
            'target_tokens': L,
            'actual_tokens': actual_T,
            'baseline': b_stats.to_dict(),
            'photon_restore': p_stats.to_dict(),
            'baseline_sample': b_text[:120],
            'photon_sample': p_text[:120],
        }
        if b_stats.status == 'ok' and p_stats.status == 'ok':
            row['speedup_ttft'] = round(b_stats.ttft_s / max(1e-6, p_stats.ttft_s), 2)
            row['speedup_decode'] = round(p_stats.decode_tok_s / max(1e-6, b_stats.decode_tok_s), 2)
            row['speedup_total'] = round(b_stats.total_s / max(1e-6, p_stats.total_s), 2)
            row['vram_saved_mib'] = round(b_stats.peak_vram_mib - p_stats.peak_vram_mib, 1)
            print(
                f'T={actual_T:6d} | TTFT {b_stats.ttft_s:6.2f}s -> {p_stats.ttft_s:6.2f}s ({row["speedup_ttft"]:.2f}x) '
                f'| Dec {b_stats.decode_tok_s:5.1f} -> {p_stats.decode_tok_s:5.1f} tok/s '
                f'| VRAM {b_stats.peak_vram_mib:7.1f} -> {p_stats.peak_vram_mib:7.1f} MiB '
                f'| CPU {p_stats.cpu_offload_mib:6.1f} MiB ({p_stats.offload_dtype}) | KV -{p_stats.kv_reduction_pct:.1f}%',
                flush=True,
            )
        else:
            print(
                f'T={actual_T:6d} | baseline={b_stats.status} | photon={p_stats.status} '
                f'(TTFT {p_stats.ttft_s:.2f}s, Dec {p_stats.decode_tok_s:.2f} tok/s, VRAM {p_stats.peak_vram_mib:.1f} MiB, '
                f'CPU {p_stats.cpu_offload_mib:.1f} MiB [{p_stats.offload_dtype}], KV -{p_stats.kv_reduction_pct:.1f}%)',
                flush=True,
            )
        results['speed_benchmarks'].append(row)

    if not args.skip_needle:
        print(f'\n=== Needle-in-a-Haystack Benchmark ({args.model}) ===', flush=True)
        needle_lengths = [L for L in lengths if L >= 2048]
        for idx, L in enumerate(needle_lengths):
            code, label = NEEDLES[idx % len(NEEDLES)]
            _, ids = build_long_needle_prompt(engine, L, code, label, depth=0.25, seed=200 + idx)
            actual_T = ids.shape[1]
            if args.baseline_max_len > 0 and L > args.baseline_max_len:
                b_text = ''
                b_stats = GenerationStats(
                    mode='baseline', prompt_tokens=actual_T, generated_tokens=0,
                    ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                    peak_vram_mib=0.0, final_kv_slots=0, kv_reduction_pct=0.0, offload_dtype='none',
                    status='skipped_vram_guard', error=f'L={L} > baseline_max_len={args.baseline_max_len}',
                )
            else:
                b_text, b_stats = engine.generate_baseline(ids, max_new_tokens=20)
            p_text, p_stats = engine.generate_photon(ids, max_new_tokens=20, use_restore=True)
            nrow = {
                'target_tokens': L,
                'actual_tokens': actual_T,
                'depth': 0.25,
                'gold': code,
                'baseline_hit': (code in b_text) if b_stats.status == 'ok' else False,
                'baseline_out': b_text[:40],
                'baseline_status': b_stats.status,
                'photon_hit': (code in p_text) if p_stats.status == 'ok' else False,
                'photon_out': p_text[:40],
                'photon_status': p_stats.status,
                'photon_kv_reduction_pct': p_stats.kv_reduction_pct,
                'photon_vram_mib': p_stats.peak_vram_mib,
                'photon_cpu_offload_mib': p_stats.cpu_offload_mib,
            }
            print(
                f'Needle T={actual_T:6d} gold={code:12s} | base={nrow["baseline_hit"]} ({nrow["baseline_status"]}) '
                f'| photon={nrow["photon_hit"]} ({nrow["photon_out"][:20]}, KV -{p_stats.kv_reduction_pct}%, CPU {p_stats.cpu_offload_mib:.1f} MiB)',
                flush=True,
            )
            results['needle_benchmarks'].append(nrow)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSaved benchmark report to {out_path}', flush=True)


def cmd_generate(args):
    engine = PhotonEngine.from_pretrained(
        model_id=args.model,
        adapter_path=args.adapter or None,
        load_4bit=not args.no_4bit,
        quant_backend=args.quant_backend,
        chunk_size=args.chunk_size,
        restore_blocks=args.restore_blocks,
        offload_dtype=args.offload_dtype,
        pyramid=not args.no_pyramid,
        pyramid_mid_blocks=args.pyramid_mid_blocks,
        use_static_cache=not args.no_static_cache,
        compile_decode=args.compile_decode,
    )
    prompt_text = Path(args.prompt_file).read_text(encoding='utf-8') if args.prompt_file else args.prompt
    formatted = engine.format_chat(prompt_text)
    ids = engine.tok(formatted, return_tensors='pt', add_special_tokens=False)['input_ids']
    if args.baseline:
        text, stats = engine.generate_baseline(ids, max_new_tokens=args.max_new)
    else:
        text, stats = engine.generate_photon(ids, max_new_tokens=args.max_new, use_restore=not args.no_restore)
    print(text)
    print('\n--- Stats ---')
    print(json.dumps(stats.to_dict(), indent=2))


def cmd_chat(args):
    engine = PhotonEngine.from_pretrained(
        model_id=args.model,
        adapter_path=args.adapter or None,
        load_4bit=not args.no_4bit,
        quant_backend=args.quant_backend,
        chunk_size=args.chunk_size,
        restore_blocks=args.restore_blocks,
        offload_dtype=args.offload_dtype,
        pyramid=not args.no_pyramid,
        pyramid_mid_blocks=args.pyramid_mid_blocks,
        use_static_cache=not args.no_static_cache,
        compile_decode=args.compile_decode,
    )
    session = engine.create_session(system_text=args.system or None)
    print(f'PHOTON Multi-Turn Session ready (quant={engine.quant_backend}, pyramid={engine.pyramid}, offload={engine.offload_dtype}). Type /reset or /quit.')
    while True:
        try:
            user_text = input('\nYou> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text in ('/quit', '/exit'):
            break
        if user_text == '/reset':
            session.reset()
            print('[session reset]')
            continue
        reply, stats = session.chat(user_text, max_new_tokens=args.max_new, use_restore=not args.no_restore)
        print(f'\nAssistant> {reply}')
        print(
            f'[turn={session.turn_count} total_tok={stats.prompt_tokens} kv_slots={stats.final_kv_slots} '
            f'(-{stats.kv_reduction_pct}%) L3={stats.pyramid_l3_slots} L2={stats.pyramid_l2_slots} '
            f'restored={stats.restored_blocks} ttft={stats.ttft_s:.2f}s dec={stats.decode_tok_s:.1f} tok/s]'
        )


def main():
    ap = argparse.ArgumentParser(prog='photon-plugin', description='PHOTON-Plug CLI for frozen-weight KV compression')
    sub = ap.add_subparsers(dest='cmd', required=True)

    pc = sub.add_parser('calibrate', help='Calibrate an external FP32 PHOTON adapter on a frozen model')
    pc.add_argument('--model', required=True)
    pc.add_argument('--no-4bit', action='store_true')
    pc.add_argument('--chunk-sizes', default='4,4', help='Comma-separated hierarchy e.g. 4,4 (16x) or 4,4,4 (64x)')
    pc.add_argument('--r-expand', type=int, default=1)
    pc.add_argument('--rank', type=int, default=32, help='Low-rank bottleneck dim (0 = full-rank legacy; 32/64 = compact LoRA-style)')
    pc.add_argument('--save-dtype', choices=['bf16', 'fp32'], default='bf16')
    pc.add_argument('--seq-len', type=int, default=1408)
    pc.add_argument('--prefix-len', type=int, default=1280)
    pc.add_argument('--keep-tail', type=int, default=64)
    pc.add_argument('--keep-sink', type=int, default=4)
    pc.add_argument('--steps', type=int, default=100)
    pc.add_argument('--lr', type=float, default=2e-4)
    pc.add_argument('--warmup', type=int, default=15)
    pc.add_argument('--alpha-rec', type=float, default=0.3)
    pc.add_argument('--corpus', default='', help='Optional text/jsonl corpus path')
    pc.add_argument('--out', default='photon_adapter.safetensors')
    pc.set_defaults(func=cmd_calibrate)

    pe = sub.add_parser('export', help='Export a self-contained PHOTON safetensors package directory')
    pe.add_argument('--model', required=True, help='Base HF model ID or local safetensors directory')
    pe.add_argument('--adapter', required=True, help='Path to calibrated .safetensors adapter')
    pe.add_argument('--out', required=True, help='Output directory for exported PHOTON model')
    pe.add_argument('--single-safetensors', action='store_true', help='Merge base model + PHOTON adapter into ONE single model.safetensors (streaming, ~8 MiB RAM)')
    pe.add_argument('--bundle-weights', action='store_true', help='Link/copy base safetensors shards alongside photon_adapter.safetensors')
    pe.add_argument('--chunk-size', type=int, default=512)
    pe.add_argument('--restore-blocks', type=int, default=8)
    pe.add_argument('--query-tail', type=int, default=24)
    pe.add_argument('--offload-dtype', choices=['int8', 'bf16', 'recompute'], default='int8')
    pe.set_defaults(func=cmd_export)

    pb = sub.add_parser('benchmark', help='Run apples-to-apples speed/VRAM/Needle benchmarks')
    pb.add_argument('--model', required=True, help='HF model ID or exported PHOTON directory')
    pb.add_argument('--adapter', default='')
    pb.add_argument('--no-4bit', action='store_true')
    pb.add_argument('--quant-backend', choices=['bnb4', 'torchao-int4', 'torchao-int8', 'none'], default=None)
    pb.add_argument('--lengths', default='1024,4096,16384,32768')
    pb.add_argument('--max-new', type=int, default=64)
    pb.add_argument('--chunk-size', type=int, default=None)
    pb.add_argument('--restore-blocks', type=int, default=None)
    pb.add_argument('--query-tail', type=int, default=None)
    pb.add_argument('--offload-dtype', choices=['int8', 'bf16', 'recompute'], default=None)
    pb.add_argument('--no-pyramid', action='store_true', help='Disable L2/L3 distance pyramid folding')
    pb.add_argument('--pyramid-mid-blocks', type=int, default=256)
    pb.add_argument('--no-static-cache', action='store_true')
    pb.add_argument('--compile-decode', choices=['auto', 'true', 'false'], default='auto')
    pb.add_argument('--baseline-max-len', type=int, default=16384)
    pb.add_argument('--skip-needle', action='store_true')
    pb.add_argument('--out', default='benchmark_cli.json')
    pb.set_defaults(func=cmd_benchmark)

    pg = sub.add_parser('generate', help='Generate text with photon-plugin')
    pg.add_argument('--model', required=True, help='HF model ID or exported PHOTON directory')
    pg.add_argument('--adapter', default='')
    pg.add_argument('--no-4bit', action='store_true')
    pg.add_argument('--quant-backend', choices=['bnb4', 'torchao-int4', 'torchao-int8', 'none'], default=None)
    pg.add_argument('--prompt', default='')
    pg.add_argument('--prompt-file', default='')
    pg.add_argument('--max-new', type=int, default=128)
    pg.add_argument('--chunk-size', type=int, default=None)
    pg.add_argument('--restore-blocks', type=int, default=None)
    pg.add_argument('--offload-dtype', choices=['int8', 'bf16', 'recompute'], default=None)
    pg.add_argument('--no-pyramid', action='store_true')
    pg.add_argument('--pyramid-mid-blocks', type=int, default=256)
    pg.add_argument('--no-static-cache', action='store_true')
    pg.add_argument('--compile-decode', choices=['auto', 'true', 'false'], default='auto')
    pg.add_argument('--no-restore', action='store_true')
    pg.add_argument('--baseline', action='store_true')
    pg.set_defaults(func=cmd_generate)

    pch = sub.add_parser('chat', help='Interactive multi-turn PHOTON chat session')
    pch.add_argument('--model', required=True, help='HF model ID or exported PHOTON directory')
    pch.add_argument('--adapter', default='')
    pch.add_argument('--no-4bit', action='store_true')
    pch.add_argument('--quant-backend', choices=['bnb4', 'torchao-int4', 'torchao-int8', 'none'], default=None)
    pch.add_argument('--system', default='')
    pch.add_argument('--max-new', type=int, default=256)
    pch.add_argument('--chunk-size', type=int, default=None)
    pch.add_argument('--restore-blocks', type=int, default=None)
    pch.add_argument('--offload-dtype', choices=['int8', 'bf16', 'recompute'], default=None)
    pch.add_argument('--no-pyramid', action='store_true')
    pch.add_argument('--pyramid-mid-blocks', type=int, default=256)
    pch.add_argument('--no-static-cache', action='store_true')
    pch.add_argument('--compile-decode', choices=['auto', 'true', 'false'], default='auto')
    pch.add_argument('--no-restore', action='store_true')
    pch.set_defaults(func=cmd_chat)

    args = ap.parse_args()
    if hasattr(args, 'compile_decode') and isinstance(args.compile_decode, str):
        args.compile_decode = True if args.compile_decode == 'true' else (False if args.compile_decode == 'false' else 'auto')
    args.func(args)


if __name__ == '__main__':
    main()
