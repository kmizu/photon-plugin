"""PhotonEngine: Production-grade scaffold for frozen-weight PHOTON KV compression.

Features (v0.2):
- Streaming Chunked Prefill: processes long prompts in fixed chunks (e.g. 512 tokens),
  compressing older blocks (1/16 or 1/64) on the fly so GPU VRAM stays bounded.
- INT8 / BF16 CPU-Offloaded Raw Block Store: offloads compressed blocks' raw KV to CPU RAM
  with optional per-token symmetric INT8 quantization (50% RAM & bandwidth savings),
  and restores only top-k relevant blocks (<1ms H2D copy) via RoPE-free Centered Value Routing.
- Self-Contained Safetensors Export & Load: `export_photon_model()` creates a distributable
  directory (bundled safetensors weights or lightweight adapter-only reference) loadable via
  `PhotonEngine.from_pretrained("./my-photon-model")`.
- Automatic Hybrid Support: Pure Transformers (Qwen2.5, Llama, GPT-2) and Hybrid models (Gemma-4).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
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
    offload_dtype: str = 'int8'
    cpu_offload_mib: float = 0.0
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


def pack_kv_cpu(t: torch.Tensor, offload_dtype: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack a raw KV block [B, H, block, D] to CPU RAM in int8 (symmetric) or bf16."""
    if offload_dtype == 'int8':
        tf = t.float()
        scale = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = (tf / scale).round().clamp(-127, 127).to(torch.int8)
        return q.to('cpu', non_blocking=True), scale.to('cpu', dtype=torch.float16, non_blocking=True)
    return t.to('cpu', dtype=torch.bfloat16, non_blocking=True), None


def unpack_kv_gpu(packed: tuple[torch.Tensor, torch.Tensor | None], device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
    """Restore a packed CPU KV block back to GPU in target_dtype."""
    q, scale = packed
    if scale is not None:
        return q.to(device, dtype=target_dtype, non_blocking=True) * scale.to(device, dtype=target_dtype, non_blocking=True)
    return q.to(device, dtype=target_dtype, non_blocking=True)


def packed_nbytes(packed: tuple[torch.Tensor, torch.Tensor | None]) -> int:
    q, scale = packed
    return q.numel() * q.element_size() + (0 if scale is None else scale.numel() * scale.element_size())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def export_photon_model(
    model_id_or_dir: str,
    adapter_path: str | Path,
    out_dir: str | Path,
    bundle_weights: bool = False,
    chunk_size: int = 512,
    restore_blocks: int = 8,
    query_tail: int = 24,
    offload_dtype: str = 'int8',
) -> dict[str, Any]:
    """Export a PHOTON-converted model package to `out_dir`.

    - Default (`bundle_weights=False`): writes a lightweight self-describing directory
      containing `photon_adapter.safetensors`, `photon_config.json`, and `photon_manifest.json`
      referencing `base_model`.
    - Bundled (`bundle_weights=True`): also links/copies the base model's safetensors shards,
      config, and tokenizer into `out_dir` (never mutating source files), producing a 100%
      self-contained safetensors directory loadable offline via `PhotonEngine.from_pretrained(out_dir)`.
    """
    adapter_path = Path(adapter_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate adapter loads cleanly and read its metadata
    plug = PhotonPlug.load_adapter(adapter_path, device='cpu')
    dst_adapter = out_dir / 'photon_adapter.safetensors'
    if adapter_path != dst_adapter:
        shutil.copy2(adapter_path, dst_adapter)

    bundled_files: list[str] = []
    base_model_ref = model_id_or_dir
    if bundle_weights:
        src_dir = Path(model_id_or_dir)
        if not src_dir.exists():
            from huggingface_hub import snapshot_download
            src_dir = Path(snapshot_download(model_id_or_dir, local_files_only=False))
        for item in src_dir.iterdir():
            if item.is_dir() or item.name.startswith('.'):
                continue
            if item.suffix in ('.safetensors', '.json', '.jinja', '.model', '.txt') or item.name in ('LICENSE', 'README.md'):
                dst_file = out_dir / item.name
                if not dst_file.exists():
                    try:
                        os.link(item.resolve(), dst_file)
                    except OSError:
                        shutil.copy2(item.resolve(), dst_file)
                bundled_files.append(item.name)
        base_model_ref = '.'

    photon_cfg = {
        'format': 'photon-plugin-v2',
        'base_model': base_model_ref,
        'original_model_id': model_id_or_dir,
        'bundled_weights': bundle_weights,
        'adapter_file': 'photon_adapter.safetensors',
        'runtime_defaults': {
            'chunk_size': chunk_size,
            'restore_blocks': restore_blocks,
            'query_tail': query_tail,
            'offload_dtype': offload_dtype,
        },
        'adapter_config': {
            'n_layers': plug.cfg.n_layers,
            'n_kv_heads': plug.cfg.n_kv_heads,
            'head_dim': plug.cfg.head_dim,
            'chunk_sizes': list(plug.cfg.chunk_sizes),
            'r_expand': plug.cfg.r_expand,
            'local_window': plug.cfg.local_window,
            'keep_sink': plug.cfg.keep_sink,
            'target_layers': None if plug.cfg.target_layers is None else list(plug.cfg.target_layers),
        },
    }
    (out_dir / 'photon_config.json').write_text(json.dumps(photon_cfg, indent=2), encoding='utf-8')

    manifest = {
        'adapter_file': 'photon_adapter.safetensors',
        'adapter_bytes': dst_adapter.stat().st_size,
        'adapter_sha256': sha256_file(dst_adapter),
        'bundled_weights': bundle_weights,
        'bundled_files': sorted(bundled_files),
    }
    (out_dir / 'photon_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return {'out_dir': str(out_dir), 'config': photon_cfg, 'manifest': manifest}


class PhotonEngine:
    """Unified inference & benchmarking engine wrapping any frozen HF CausalLM + PHOTON-Plug."""

    def __init__(
        self,
        model,
        tokenizer,
        plug: PhotonPlug,
        chunk_size: int = 512,
        restore_blocks: int = 8,
        query_tail: int = 24,
        offload_dtype: str = 'int8',
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.plug = plug.eval()
        self.device = next(model.parameters()).device
        self.chunk_size = chunk_size
        self.restore_blocks = restore_blocks
        self.query_tail = query_tail
        self.offload_dtype = offload_dtype
        self.first_active = plug.cfg.active_layers[0]

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path,
        adapter_path: str | Path | None = None,
        load_4bit: bool = True,
        c1: int = 4,
        c2: int = 4,
        chunk_sizes: tuple[int, ...] | None = None,
        r_expand: int = 1,
        local_window: int = 64,
        keep_sink: int = 4,
        chunk_size: int | None = None,
        restore_blocks: int | None = None,
        query_tail: int | None = None,
        offload_dtype: str | None = None,
        device: str = 'cuda',
    ) -> 'PhotonEngine':
        # Auto-detect exported PHOTON directory:
        # 1) Single-safetensors format (`model.safetensors` with embedded photon_format metadata)
        # 2) Directory package (`photon_config.json` + `photon_adapter.safetensors`)
        p = Path(str(model_id))
        single_st = p / 'model.safetensors' if p.is_dir() else None
        detected_single = False
        if single_st is not None and single_st.exists():
            from safetensors import safe_open
            with safe_open(str(single_st), framework='pt', device='cpu') as f:
                meta = f.metadata() or {}
            if meta.get('photon_format') == 'single-safetensors-v1':
                detected_single = True
                resolved_model = str(p)
                if adapter_path is None:
                    adapter_path = single_st
                rd = json.loads(meta.get('photon_runtime_defaults', '{}'))
                chunk_size = chunk_size if chunk_size is not None else rd.get('chunk_size', 512)
                restore_blocks = restore_blocks if restore_blocks is not None else rd.get('restore_blocks', 8)
                query_tail = query_tail if query_tail is not None else rd.get('query_tail', 24)
                offload_dtype = offload_dtype if offload_dtype is not None else rd.get('offload_dtype', 'int8')

        if not detected_single and p.is_dir() and (p / 'photon_config.json').exists():
            pcfg = json.loads((p / 'photon_config.json').read_text(encoding='utf-8'))
            base_ref = pcfg['base_model']
            resolved_model = str(p) if base_ref == '.' else base_ref
            if adapter_path is None:
                adapter_path = p / pcfg['adapter_file']
            rd = pcfg.get('runtime_defaults', {})
            chunk_size = chunk_size if chunk_size is not None else rd.get('chunk_size', 512)
            restore_blocks = restore_blocks if restore_blocks is not None else rd.get('restore_blocks', 8)
            query_tail = query_tail if query_tail is not None else rd.get('query_tail', 24)
            offload_dtype = offload_dtype if offload_dtype is not None else rd.get('offload_dtype', 'int8')
        elif not detected_single:
            resolved_model = str(model_id)
            chunk_size = 512 if chunk_size is None else chunk_size
            restore_blocks = 8 if restore_blocks is None else restore_blocks
            query_tail = 24 if query_tail is None else query_tail
            offload_dtype = 'int8' if offload_dtype is None else offload_dtype

        tok = AutoTokenizer.from_pretrained(resolved_model)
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
                resolved_model,
                dtype=torch.bfloat16,
                device_map={'': 0},
                quantization_config=quant,
                low_cpu_mem_usage=True,
                use_kernels=False,
            ).eval()
        else:
            dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                resolved_model,
                dtype=dtype,
                device_map={'': 0} if device.startswith('cuda') else None,
                low_cpu_mem_usage=True,
                use_kernels=False,
            ).eval()

        for param in model.parameters():
            param.requires_grad_(False)

        actual_device = next(model.parameters()).device
        if adapter_path is not None and str(adapter_path):
            plug = PhotonPlug.load_adapter(adapter_path, device=str(actual_device)).eval()
        else:
            plug = PhotonPlug.from_model_config(
                model.config,
                c1=c1,
                c2=c2,
                chunk_sizes=chunk_sizes,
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
            offload_dtype=offload_dtype,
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
                offload_dtype='none',
            )
            del cache, out
            return text, stats
        except torch.cuda.OutOfMemoryError as e:
            reset_vram(self.device)
            return '', GenerationStats(
                mode='baseline', prompt_tokens=T, generated_tokens=0,
                ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                peak_vram_mib=peak_vram_mib(self.device), final_kv_slots=0, kv_reduction_pct=0.0,
                offload_dtype='none', status='OOM', error=str(e)[:200],
            )

    @torch.inference_mode()
    def _chunked_prefill_compress(
        self,
        pre_ids: torch.Tensor,
        offload_raw: bool = True,
    ) -> tuple[DynamicCache, dict[int, list[tuple[Any, Any]]], int, int, int]:
        """Process pre_ids in chunks, compressing older blocks on the fly and offloading raw KV to CPU."""
        B, T_pre = pre_ids.shape
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window

        cache = None
        offloaded: dict[int, list[tuple[Any, Any]]] = {i: [] for i in self.plug.cfg.active_layers}
        offload_bytes = 0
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

                    k, v = src_lay.keys, src_lay.values
                    k_pre, v_pre = k[:, :, :prefix_slots, :], v[:, :, :prefix_slots, :]
                    k_mid = k[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    v_mid = v[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    k_tail = k[:, :, prefix_slots + flush_tokens:, :]
                    v_tail = v[:, :, prefix_slots + flush_tokens:, :]

                    if offload_raw:
                        for b in range(n_flush):
                            s0 = b * block
                            pk = pack_kv_cpu(k_mid[:, :, s0:s0 + block, :], self.offload_dtype)
                            pv = pack_kv_cpu(v_mid[:, :, s0:s0 + block, :], self.offload_dtype)
                            offload_bytes += packed_nbytes(pk) + packed_nbytes(pv)
                            offloaded[i].append((pk, pv))

                    k_c, v_c, _ = self.plug.adapters[str(i)](k_mid, v_mid)
                    set_layer_kv(
                        new_cache, i,
                        torch.cat([k_pre, k_c, k_tail], dim=2),
                        torch.cat([v_pre, v_c, v_tail], dim=2),
                    )

                cache = new_cache
                n_comp_blocks += n_flush

        return cache, offloaded, sink_len, n_comp_blocks, offload_bytes

    @torch.inference_mode()
    def _restore_top_blocks(
        self,
        comp_cache: DynamicCache,
        offloaded: dict[int, list[tuple[Any, Any]]],
        q_ids: torch.Tensor,
        T_pre: int,
        sink_len: int,
        n_comp_blocks: int,
    ) -> tuple[DynamicCache, list[int]]:
        """RoPE-free Centered Value Routing over coarse cache -> H2D restore top-k blocks from CPU."""
        if n_comp_blocks == 0 or self.restore_blocks <= 0:
            return comp_cache, []

        S_q = q_ids.shape[1]
        comp_len = comp_cache.layers[self.first_active].keys.shape[2]
        pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=self.device).unsqueeze(0)

        probe_cache = clone_cache(comp_cache)
        _ = self.model(input_ids=q_ids, past_key_values=probe_cache, position_ids=pos_q, use_cache=True)

        block_scores = torch.zeros(n_comp_blocks, device=self.device, dtype=torch.float32)
        r = self.plug.cfg.r_expand
        for i in self.plug.cfg.active_layers:
            v_coarse = comp_cache.layers[i].values[0, :, sink_len:sink_len + n_comp_blocks * r, :].float()
            v_coarse = v_coarse.view(-1, n_comp_blocks, r, v_coarse.shape[-1]).mean(dim=2)
            v_q = probe_cache.layers[i].values[0, :, comp_len:, :].float()
            sim = torch.einsum(
                'hbd,hqd->hbq', F.normalize(v_coarse, dim=-1), F.normalize(v_q, dim=-1)
            )
            sim_centered = sim - sim.mean(dim=1, keepdim=True)
            block_scores += sim_centered.max(dim=-1).values.mean(dim=0)
        del probe_cache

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

        restored = make_like_cache(comp_cache)
        tail_start = sink_len + n_comp_blocks * r
        for i in range(self.plug.cfg.n_layers):
            src_lay = comp_cache.layers[i]
            if i not in self.plug.active_set:
                set_layer_kv(restored, i, src_lay.keys, src_lay.values, src_layer=src_lay)
                continue
            k_comp, v_comp = src_lay.keys, src_lay.values
            target_dtype = k_comp.dtype

            k_parts = [k_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            v_parts = [v_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            for b in range(n_comp_blocks):
                if b in top_set:
                    pk, pv = offloaded[i][b]
                    k_parts.append(unpack_kv_gpu(pk, self.device, target_dtype))
                    v_parts.append(unpack_kv_gpu(pv, self.device, target_dtype))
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
        """PHOTON-Plug chunked prefill + hierarchical KV compression + optional CPU-offloaded restore."""
        reset_vram(self.device)
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
        eos_id = self.tok.eos_token_id
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window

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

            cache, offloaded, sink_len, n_comp_blocks, offload_bytes = self._chunked_prefill_compress(
                pre_ids, offload_raw=use_restore
            )

            restored_idx: list[int] = []
            if use_restore and n_comp_blocks > 0:
                cache, restored_idx = self._restore_top_blocks(
                    cache, offloaded, q_ids, T_pre, sink_len, n_comp_blocks
                )
            del offloaded

            pos_q = torch.arange(T_pre, T, dtype=torch.long, device=self.device).unsqueeze(0)
            q_out = self.model(input_ids=q_ids, past_key_values=cache, position_ids=pos_q, use_cache=True)
            cache = q_out.past_key_values
            next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
            gpu_sync(self.device)
            t_first = time.perf_counter()

            generated = [next_tok]
            cur_pos = T
            r = self.plug.cfg.r_expand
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

                raw_len = cache.layers[self.first_active].keys.shape[2] - fixed_prefix_slots
                if raw_len >= keep_tail + block + q_tail:
                    new_cache = make_like_cache(cache)
                    for i in range(self.plug.cfg.n_layers):
                        src_lay = cache.layers[i]
                        if i not in self.plug.active_set:
                            set_layer_kv(new_cache, i, src_lay.keys, src_lay.values, src_layer=src_lay)
                            continue
                        k, v = src_lay.keys, src_lay.values
                        k_pre, v_pre = k[:, :, :fixed_prefix_slots, :], v[:, :, :fixed_prefix_slots, :]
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
                offload_dtype=self.offload_dtype if use_restore else 'none',
                cpu_offload_mib=round(offload_bytes / (1024 ** 2), 2),
            )
            del cache, q_out
            return text, stats
        except torch.cuda.OutOfMemoryError as e:
            reset_vram(self.device)
            return '', GenerationStats(
                mode='photon_restore' if use_restore else 'photon_compress',
                prompt_tokens=T, generated_tokens=0,
                ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                peak_vram_mib=peak_vram_mib(self.device), final_kv_slots=0, kv_reduction_pct=0.0,
                offload_dtype=self.offload_dtype, status='OOM', error=str(e)[:200],
            )
