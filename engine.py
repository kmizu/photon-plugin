"""PhotonEngine: Production-grade scaffold for frozen-weight PHOTON KV compression.

Features:
- Streaming Chunked Prefill: processes long prompts in fixed chunks (e.g. 512 tokens),
  compressing older blocks (C1*C2=16 -> 1) on the fly so GPU KV stays bounded.
- CPU-Offloaded Raw Block Store: offloads compressed blocks' raw KV to CPU RAM (bf16),
  and restores only top-k relevant blocks (<1ms H2D copy) via RoPE-free Value routing.
- Automatic Hybrid Support: works seamlessly on both Pure Transformers (Qwen2.5, Llama, GPT-2)
  and Hybrid Sliding+Full models (Gemma-4), preserving DynamicSlidingWindowLayer state.
- Accurate CUDA Profiling: synchronized TTFT, decode tok/s, total latency, peak VRAM, KV slots.
"""
from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from photon_plug import PhotonPlug, make_like_cache, set_layer_kv


@dataclass
class GenerationStats:
    mode: str
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    decode_s: float
    total_s: float
    prefill_tok_s: float
    decode_tok_s: float
    peak_vram_mib: float
    final_kv_slots: int
    kv_reduction_pct: float
    restored_blocks: int = 0
    offloaded_blocks: int = 0
    status: str = 'ok'
    error: str = ''

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clone_cache(past: DynamicCache) -> DynamicCache:
    c = make_like_cache(past)
    for i in range(len(past)):
        lay = past.layers[i]
        set_layer_kv(c, i, lay.keys.clone(), lay.values.clone(), src_layer=lay)
    return c


def gpu_sync(device: torch.device | str):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_vram(device: torch.device | str):
    gc.collect()
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mib(device: torch.device | str) -> float:
    if str(device).startswith('cuda') and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return 0.0


class PhotonEngine:
    """Unified inference & benchmarking engine wrapping any frozen HF CausalLM + PHOTON-Plug."""

    def __init__(
        self,
        model,
        tokenizer,
        plug: PhotonPlug,
        chunk_size: int = 512,
        restore_blocks: int = 6,
        query_tail: int = 32,
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.plug = plug.eval()
        self.device = next(model.parameters()).device
        self.chunk_size = chunk_size
        self.restore_blocks = restore_blocks
        self.query_tail = query_tail
        self.first_active = plug.cfg.active_layers[0]

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        adapter_path: str | Path | None = None,
        load_4bit: bool = True,
        c1: int = 4,
        c2: int = 4,
        r_expand: int = 1,
        local_window: int = 64,
        keep_sink: int = 4,
        chunk_size: int = 512,
        restore_blocks: int = 6,
        query_tail: int = 32,
        device: str = 'cuda',
    ) -> 'PhotonEngine':
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        if load_4bit and device.startswith('cuda'):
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
            dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map={'': 0} if device.startswith('cuda') else None,
                low_cpu_mem_usage=True,
            ).eval()

        for p in model.parameters():
            p.requires_grad_(False)

        actual_device = next(model.parameters()).device
        if adapter_path is not None and str(adapter_path):
            plug = PhotonPlug.load_adapter(adapter_path, device=str(actual_device)).eval()
        else:
            plug = PhotonPlug.from_model_config(
                model.config,
                c1=c1,
                c2=c2,
                r_expand=r_expand,
                local_window=local_window,
                keep_sink=keep_sink,
            ).to(actual_device).eval()

        return cls(
            model=model,
            tokenizer=tok,
            plug=plug,
            chunk_size=chunk_size,
            restore_blocks=restore_blocks,
            query_tail=query_tail,
        )

    def format_chat(self, user_text: str, system_text: str | None = None) -> str:
        msgs = ([{'role': 'system', 'content': system_text}] if system_text else []) + [
            {'role': 'user', 'content': user_text}
        ]
        if hasattr(self.tok, 'apply_chat_template') and self.tok.chat_template:
            try:
                return self.tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return (f'{system_text}\n\n' if system_text else '') + user_text + '\nAnswer:'

    @torch.inference_mode()
    def generate_baseline(self, input_ids: torch.Tensor, max_new_tokens: int = 64) -> tuple[str, GenerationStats]:
        """Standard full-KV greedy generation for apples-to-apples benchmarking."""
        reset_vram(self.device)
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
        eos_id = self.tok.eos_token_id

        try:
            gpu_sync(self.device)
            t_start = time.perf_counter()

            # Full prefill
            out = self.model(input_ids=input_ids, use_cache=True)
            cache = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gpu_sync(self.device)
            t_first = time.perf_counter()

            generated = [next_tok]
            cur_pos = T
            for _ in range(max_new_tokens - 1):
                if eos_id is not None and next_tok.item() == eos_id:
                    break
                step = self.model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=self.device),
                    use_cache=True,
                )
                cache = step.past_key_values
                next_tok = step.logits[:, -1:, :].argmax(dim=-1)
                generated.append(next_tok)
                cur_pos += 1

            gpu_sync(self.device)
            t_end = time.perf_counter()

            final_kv = cache.layers[self.first_active].keys.shape[2]
            text = self.tok.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True).strip()
            ttft = t_first - t_start
            dec_s = max(1e-6, t_end - t_first)
            n_gen = len(generated)
            stats = GenerationStats(
                mode='baseline',
                prompt_tokens=T,
                generated_tokens=n_gen,
                ttft_s=round(ttft, 4),
                decode_s=round(dec_s, 4),
                total_s=round(t_end - t_start, 4),
                prefill_tok_s=round(T / max(1e-6, ttft), 1),
                decode_tok_s=round(max(0, n_gen - 1) / dec_s, 2) if n_gen > 1 else 0.0,
                peak_vram_mib=peak_vram_mib(self.device),
                final_kv_slots=final_kv,
                kv_reduction_pct=0.0,
            )
            del cache, out
            return text, stats
        except torch.cuda.OutOfMemoryError as e:
            reset_vram(self.device)
            return '', GenerationStats(
                mode='baseline',
                prompt_tokens=T,
                generated_tokens=0,
                ttft_s=0.0,
                decode_s=0.0,
                total_s=0.0,
                prefill_tok_s=0.0,
                decode_tok_s=0.0,
                peak_vram_mib=peak_vram_mib(self.device),
                final_kv_slots=0,
                kv_reduction_pct=0.0,
                status='OOM',
                error=str(e)[:200],
            )

    @torch.inference_mode()
    def _chunked_prefill_compress(
        self,
        pre_ids: torch.Tensor,
        offload_raw: bool = True,
    ) -> tuple[DynamicCache, dict[int, list[tuple[torch.Tensor, torch.Tensor]]], int, int]:
        """Process pre_ids in chunks of self.chunk_size, compressing older blocks to 1/16 on the fly.

        Returns:
            cache: GPU DynamicCache holding [sink | compressed blocks | raw tail]
            offloaded: {layer_idx: [(k_cpu_bf16, v_cpu_bf16), ...]} per compressed block
            sink_len: actual raw sink tokens kept
            n_comp_blocks: number of 16-token blocks compressed
        """
        B, T_pre = pre_ids.shape
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window

        cache = None
        offloaded: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {
            i: [] for i in self.plug.cfg.active_layers
        }
        sink_len = 0
        n_comp_blocks = 0
        r = self.plug.cfg.r_expand

        for pos in range(0, T_pre, self.chunk_size):
            chunk = pre_ids[:, pos:pos + self.chunk_size]
            c_len = chunk.shape[1]
            pos_ids = torch.arange(pos, pos + c_len, dtype=torch.long, device=self.device).unsqueeze(0)

            out = self.model(
                input_ids=chunk,
                past_key_values=cache,
                position_ids=pos_ids,
                use_cache=True,
            )
            cache = out.past_key_values
            del out

            if sink_len == 0:
                sink_len = min(keep_sink, cache.layers[self.first_active].keys.shape[2])

            # Check how many raw tokens sit after [sink | compressed_slots]
            prefix_slots = sink_len + n_comp_blocks * r
            cur_len = cache.layers[self.first_active].keys.shape[2]
            raw_len = cur_len - prefix_slots
            compressible = max(0, raw_len - keep_tail)
            n_flush = compressible // block

            if n_flush > 0:
                flush_tokens = n_flush * block
                new_cache = make_like_cache(cache)
                for i in range(self.plug.cfg.n_layers):
                    src_lay = cache.layers[i]
                    if i not in self.plug.active_set:
                        set_layer_kv(new_cache, i, src_lay.keys, src_lay.values, src_layer=src_lay)
                        continue

                    k = src_lay.keys
                    v = src_lay.values
                    k_pre = k[:, :, :prefix_slots, :]
                    v_pre = v[:, :, :prefix_slots, :]
                    k_mid = k[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    v_mid = v[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    k_tail = k[:, :, prefix_slots + flush_tokens:, :]
                    v_tail = v[:, :, prefix_slots + flush_tokens:, :]

                    if offload_raw:
                        # Store each 16-token block on CPU RAM in bf16 for fast on-demand restoration
                        for b in range(n_flush):
                            s0 = b * block
                            kb = k_mid[:, :, s0:s0 + block, :].to('cpu', dtype=torch.bfloat16, non_blocking=True)
                            vb = v_mid[:, :, s0:s0 + block, :].to('cpu', dtype=torch.bfloat16, non_blocking=True)
                            offloaded[i].append((kb, vb))

                    k_c, v_c, _ = self.plug.adapters[str(i)](k_mid, v_mid)
                    k_out = torch.cat([k_pre, k_c, k_tail], dim=2)
                    v_out = torch.cat([v_pre, v_c, v_tail], dim=2)
                    set_layer_kv(new_cache, i, k_out, v_out)

                cache = new_cache
                n_comp_blocks += n_flush

        return cache, offloaded, sink_len, n_comp_blocks

    @torch.inference_mode()
    def _restore_top_blocks(
        self,
        comp_cache: DynamicCache,
        offloaded: dict[int, list[tuple[torch.Tensor, torch.Tensor]]],
        q_ids: torch.Tensor,
        T_pre: int,
        sink_len: int,
        n_comp_blocks: int,
    ) -> tuple[DynamicCache, list[int]]:
        """RoPE-free Value routing over 1/16 coarse cache -> H2D restore only top-k blocks from CPU."""
        if n_comp_blocks == 0 or self.restore_blocks <= 0:
            return comp_cache, []

        S_q = q_ids.shape[1]
        comp_len = comp_cache.layers[self.first_active].keys.shape[2]
        pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=self.device).unsqueeze(0)

        # Probe pass to obtain question-side Values
        probe_cache = clone_cache(comp_cache)
        _ = self.model(input_ids=q_ids, past_key_values=probe_cache, position_ids=pos_q, use_cache=True)

        block_scores = torch.zeros(n_comp_blocks, device=self.device, dtype=torch.float32)
        r = self.plug.cfg.r_expand
        for i in self.plug.cfg.active_layers:
            v_coarse = comp_cache.layers[i].values[0, :, sink_len:sink_len + n_comp_blocks * r, :].float()
            v_coarse = v_coarse.view(-1, n_comp_blocks, r, v_coarse.shape[-1]).mean(dim=2)
            v_q = probe_cache.layers[i].values[0, :, comp_len:, :].float()
            # Centered (IDF-like) cosine similarity: subtract per-query-token mean across all blocks
            # so common/filler tokens cancel out and rare needle-matching tokens spike!
            sim = torch.einsum(
                'hbd,hqd->hbq', F.normalize(v_coarse, dim=-1), F.normalize(v_q, dim=-1)
            )  # [H, n_blocks, S_q]
            sim_centered = sim - sim.mean(dim=1, keepdim=True)
            block_scores += sim_centered.max(dim=-1).values.mean(dim=0)
        del probe_cache

        # Top peaks + neighbor (+1) expansion to prevent 16-token chunk boundary splits
        n_peaks = max(1, self.restore_blocks // 2)
        peaks = torch.topk(block_scores, min(n_peaks, n_comp_blocks)).indices.tolist()
        top_set = set()
        for p in peaks:
            top_set.add(p)
            if p + 1 < n_comp_blocks:
                top_set.add(p + 1)
        for b in torch.argsort(block_scores, descending=True).tolist():
            if len(top_set) >= min(self.restore_blocks, n_comp_blocks):
                break
            top_set.add(b)
        top_idx = sorted(top_set)

        # Splice only the chosen CPU-offloaded raw blocks into GPU cache
        restored = make_like_cache(comp_cache)
        tail_start = sink_len + n_comp_blocks * r
        for i in range(self.plug.cfg.n_layers):
            src_lay = comp_cache.layers[i]
            if i not in self.plug.active_set:
                set_layer_kv(restored, i, src_lay.keys, src_lay.values, src_layer=src_lay)
                continue
            k_comp = src_lay.keys
            v_comp = src_lay.values
            target_dtype = k_comp.dtype

            k_parts = [k_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            v_parts = [v_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            for b in range(n_comp_blocks):
                if b in top_set:
                    kb_cpu, vb_cpu = offloaded[i][b]
                    k_parts.append(kb_cpu.to(self.device, dtype=target_dtype, non_blocking=True))
                    v_parts.append(vb_cpu.to(self.device, dtype=target_dtype, non_blocking=True))
                else:
                    c0 = sink_len + b * r
                    k_parts.append(k_comp[:, :, c0:c0 + r, :])
                    v_parts.append(v_comp[:, :, c0:c0 + r, :])
            if tail_start < k_comp.shape[2]:
                k_parts.append(k_comp[:, :, tail_start:, :])
                v_parts.append(v_comp[:, :, tail_start:, :])
            set_layer_kv(restored, i, torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2))

        return restored, top_idx

    @torch.inference_mode()
    def generate_photon(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        use_restore: bool = True,
    ) -> tuple[str, GenerationStats]:
        """PHOTON-Plug chunked prefill + 1/16 KV compression + optional CPU-offloaded dynamic restore."""
        reset_vram(self.device)
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
        eos_id = self.tok.eos_token_id
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window

        # Short-prompt bypass: exact bitwise match with baseline when no compression applies
        min_compress_len = keep_sink + keep_tail + block + self.query_tail
        if T < min_compress_len:
            text, stats = self.generate_baseline(input_ids, max_new_tokens=max_new_tokens)
            stats.mode = 'photon_bypass'
            return text, stats

        try:
            gpu_sync(self.device)
            t_start = time.perf_counter()

            q_tail = min(self.query_tail, T - 1)
            pre_ids = input_ids[:, :-q_tail]
            q_ids = input_ids[:, -q_tail:]
            T_pre = pre_ids.shape[1]

            # 1. Chunked streaming prefill & on-the-fly 1/16 compression
            cache, offloaded, sink_len, n_comp_blocks = self._chunked_prefill_compress(
                pre_ids, offload_raw=use_restore
            )

            # 2. Optional dynamic block restoration from CPU RAM
            restored_idx: list[int] = []
            if use_restore and n_comp_blocks > 0:
                cache, restored_idx = self._restore_top_blocks(
                    cache, offloaded, q_ids, T_pre, sink_len, n_comp_blocks
                )
            # Free CPU offloaded store once routing is done (single-turn)
            del offloaded

            # 3. Feed query tail through compressed/restored cache to get first output token
            pos_q = torch.arange(T_pre, T, dtype=torch.long, device=self.device).unsqueeze(0)
            q_out = self.model(input_ids=q_ids, past_key_values=cache, position_ids=pos_q, use_cache=True)
            cache = q_out.past_key_values
            next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
            gpu_sync(self.device)
            t_first = time.perf_counter()

            # 4. Autoregressive decode with streaming RecGen-style flush on raw-tail overflow
            generated = [next_tok]
            cur_pos = T
            r = self.plug.cfg.r_expand
            # Number of fixed prefix slots before raw tail (sink + compressed + restored raw blocks)
            n_restored = len(restored_idx)
            fixed_prefix_slots = sink_len + (n_comp_blocks - n_restored) * r + n_restored * block

            for _ in range(max_new_tokens - 1):
                if eos_id is not None and next_tok.item() == eos_id:
                    break
                step = self.model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=self.device),
                    use_cache=True,
                )
                cache = step.past_key_values
                next_tok = step.logits[:, -1:, :].argmax(dim=-1)
                generated.append(next_tok)
                cur_pos += 1

                # Streaming flush if raw tail overflows
                raw_len = cache.layers[self.first_active].keys.shape[2] - fixed_prefix_slots
                if raw_len >= keep_tail + block + q_tail:
                    new_cache = make_like_cache(cache)
                    for i in range(self.plug.cfg.n_layers):
                        src_lay = cache.layers[i]
                        if i not in self.plug.active_set:
                            set_layer_kv(new_cache, i, src_lay.keys, src_lay.values, src_layer=src_lay)
                            continue
                        k, v = src_lay.keys, src_lay.values
                        k_pre = k[:, :, :fixed_prefix_slots, :]
                        v_pre = v[:, :, :fixed_prefix_slots, :]
                        k_chunk = k[:, :, fixed_prefix_slots:fixed_prefix_slots + block, :]
                        v_chunk = v[:, :, fixed_prefix_slots:fixed_prefix_slots + block, :]
                        k_tail = k[:, :, fixed_prefix_slots + block:, :]
                        v_tail = v[:, :, fixed_prefix_slots + block:, :]
                        k_new, v_new, _ = self.plug.adapters[str(i)](k_chunk, v_chunk)
                        set_layer_kv(
                            new_cache, i,
                            torch.cat([k_pre, k_new, k_tail], dim=2),
                            torch.cat([v_pre, v_new, v_tail], dim=2),
                        )
                    cache = new_cache
                    fixed_prefix_slots += r

            gpu_sync(self.device)
            t_end = time.perf_counter()

            final_kv = cache.layers[self.first_active].keys.shape[2]
            full_equiv = T + len(generated) - 1
            red_pct = round(100.0 * (1.0 - final_kv / max(1, full_equiv)), 1)
            text = self.tok.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True).strip()
            ttft = t_first - t_start
            dec_s = max(1e-6, t_end - t_first)
            n_gen = len(generated)
            stats = GenerationStats(
                mode='photon_restore' if use_restore else 'photon_compress',
                prompt_tokens=T,
                generated_tokens=n_gen,
                ttft_s=round(ttft, 4),
                decode_s=round(dec_s, 4),
                total_s=round(t_end - t_start, 4),
                prefill_tok_s=round(T / max(1e-6, ttft), 1),
                decode_tok_s=round(max(0, n_gen - 1) / dec_s, 2) if n_gen > 1 else 0.0,
                peak_vram_mib=peak_vram_mib(self.device),
                final_kv_slots=final_kv,
                kv_reduction_pct=red_pct,
                restored_blocks=len(restored_idx),
                offloaded_blocks=n_comp_blocks,
            )
            del cache, q_out
            return text, stats
        except torch.cuda.OutOfMemoryError as e:
            reset_vram(self.device)
            return '', GenerationStats(
                mode='photon_restore' if use_restore else 'photon_compress',
                prompt_tokens=T,
                generated_tokens=0,
                ttft_s=0.0,
                decode_s=0.0,
                total_s=0.0,
                prefill_tok_s=0.0,
                decode_tok_s=0.0,
                peak_vram_mib=peak_vram_mib(self.device),
                final_kv_slots=0,
                kv_reduction_pct=0.0,
                status='OOM',
                error=str(e)[:200],
            )
