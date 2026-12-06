"""Unified CLI for PHOTON-Plug: calibrate, benchmark (1K-32K), and generate.

Examples:
  python photon_cli.py benchmark --model Qwen/Qwen2.5-1.5B-Instruct --adapter photon_plug_qwen25_1.5b_v2.safetensors --lengths 1024,4096,16384,32768 --max-new 64 --out bench_qwen25_1.5b.json
  python photon_cli.py benchmark --model unsloth/gemma-4-12b-it --adapter photon_plug_gemma4_12b.safetensors --lengths 1024,4096,16384,32768 --max-new 64 --out bench_gemma4_12b.json
  python photon_cli.py generate --model unsloth/gemma-4-12b-it --adapter photon_plug_gemma4_12b.safetensors --prompt "Explain PHOTON in 3 bullets."
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from engine import PhotonEngine
from eval_needle_rope import FILLER_PARAGRAPHS, NEEDLES


def build_long_needle_prompt(engine: PhotonEngine, target_tokens: int, code: str, label: str, depth: float = 0.25, seed: int = 42) -> tuple[str, torch.Tensor]:
    rng = random.Random(seed)
    needle = f'IMPORTANT RECORD: The {label} is {code}. Remember {code} exactly.'
    # Build fast by pre-measuring average paragraph token length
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
    """Long prompt asking for a 64+ token summary so decode tok/s is measured cleanly over full max_new_tokens."""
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


def cmd_benchmark(args):
    engine = PhotonEngine.from_pretrained(
        model_id=args.model,
        adapter_path=args.adapter or None,
        load_4bit=not args.no_4bit,
        chunk_size=args.chunk_size,
        restore_blocks=args.restore_blocks,
        query_tail=args.query_tail,
    )
    lengths = [int(x) for x in args.lengths.split(',')]

    # Warmup on short prompt so CUDA kernels / bnb dequant buffers are initialized
    warm_ids = engine.tok(engine.format_chat('Say hi.'), return_tensors='pt', add_special_tokens=False)['input_ids']
    _, _ = engine.generate_baseline(warm_ids, max_new_tokens=8)

    results = {
        'model': args.model,
        'adapter': args.adapter,
        'load_4bit': not args.no_4bit,
        'chunk_size': args.chunk_size,
        'restore_blocks': args.restore_blocks,
        'max_new_tokens': args.max_new,
        'plug_cfg': engine.plug.cfg.__dict__,
        'speed_benchmarks': [],
        'needle_benchmarks': [],
    }

    print(f'\n=== Speed & VRAM Benchmark ({args.model}, max_new={args.max_new}) ===', flush=True)
    for L in lengths:
        _, ids = build_long_gen_prompt(engine, L, seed=10 + L)
        actual_T = ids.shape[1]

        if args.baseline_max_len > 0 and L > args.baseline_max_len:
            from engine import GenerationStats
            b_text = ''
            b_stats = GenerationStats(
                mode='baseline', prompt_tokens=actual_T, generated_tokens=0,
                ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                peak_vram_mib=0.0, final_kv_slots=0, kv_reduction_pct=0.0,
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
                f'T={actual_T:5d} | TTFT {b_stats.ttft_s:6.3f}s -> {p_stats.ttft_s:6.3f}s ({row["speedup_ttft"]:.2f}x) '
                f'| Dec {b_stats.decode_tok_s:5.1f} -> {p_stats.decode_tok_s:5.1f} tok/s ({row["speedup_decode"]:.2f}x) '
                f'| VRAM {b_stats.peak_vram_mib:7.1f} -> {p_stats.peak_vram_mib:7.1f} MiB ({row["vram_saved_mib"]:+.1f}) '
                f'| KV -{p_stats.kv_reduction_pct:.1f}%',
                flush=True,
            )
        else:
            print(
                f'T={actual_T:5d} | baseline={b_stats.status} (VRAM {b_stats.peak_vram_mib}) '
                f'| photon={p_stats.status} (TTFT {p_stats.ttft_s}s, Dec {p_stats.decode_tok_s} tok/s, VRAM {p_stats.peak_vram_mib} MiB, KV -{p_stats.kv_reduction_pct}%)',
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
                from engine import GenerationStats
                b_text = ''
                b_stats = GenerationStats(
                    mode='baseline', prompt_tokens=actual_T, generated_tokens=0,
                    ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                    peak_vram_mib=0.0, final_kv_slots=0, kv_reduction_pct=0.0,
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
            }
            print(
                f'Needle T={actual_T:5d} gold={code:12s} | base={nrow["baseline_hit"]} ({nrow["baseline_status"]}: {nrow["baseline_out"][:20]}) '
                f'| photon={nrow["photon_hit"]} ({nrow["photon_status"]}: {nrow["photon_out"][:20]}, KV -{p_stats.kv_reduction_pct}%)',
                flush=True,
            )
            results['needle_benchmarks'].append(nrow)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSaved benchmark report to {out_path}', flush=True)


def cmd_generate(args):
    engine = PhotonEngine.from_pretrained(
        model_id=args.model,
        adapter_path=args.adapter or None,
        load_4bit=not args.no_4bit,
        chunk_size=args.chunk_size,
        restore_blocks=args.restore_blocks,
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


def main():
    ap = argparse.ArgumentParser(prog='photon_cli', description='PHOTON-Plug CLI for frozen-weight KV compression')
    sub = ap.add_subparsers(dest='cmd', required=True)

    pb = sub.add_parser('benchmark', help='Run apples-to-apples speed/VRAM/Needle benchmarks')
    pb.add_argument('--model', required=True)
    pb.add_argument('--adapter', default='')
    pb.add_argument('--no-4bit', action='store_true')
    pb.add_argument('--lengths', default='1024,4096,16384,32768')
    pb.add_argument('--max-new', type=int, default=64)
    pb.add_argument('--chunk-size', type=int, default=512)
    pb.add_argument('--restore-blocks', type=int, default=6)
    pb.add_argument('--query-tail', type=int, default=24)
    pb.add_argument('--baseline-max-len', type=int, default=16384, help='Skip baseline above this length to avoid WDDM VRAM thrashing (0=no limit)')
    pb.add_argument('--skip-needle', action='store_true')
    pb.add_argument('--out', default='benchmark_cli.json')
    pb.set_defaults(func=cmd_benchmark)

    pg = sub.add_parser('generate', help='Generate text with PHOTON-Plug')
    pg.add_argument('--model', required=True)
    pg.add_argument('--adapter', default='')
    pg.add_argument('--no-4bit', action='store_true')
    pg.add_argument('--prompt', default='')
    pg.add_argument('--prompt-file', default='')
    pg.add_argument('--max-new', type=int, default=128)
    pg.add_argument('--chunk-size', type=int, default=512)
    pg.add_argument('--restore-blocks', type=int, default=6)
    pg.add_argument('--no-restore', action='store_true')
    pg.add_argument('--baseline', action='store_true')
    pg.set_defaults(func=cmd_generate)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
