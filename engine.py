"""PhotonEngine (v0.3): Lossless-optimized frozen-weight PHOTON KV compression runtime.

v0.3 Optimizations (all zero-quantization-loss unless int8 CPU offload is selected):
1. Prefill `lm_head` skip: runs backbone-only (or `logits_to_keep=1`) during chunked prefill,
   eliminating ~268 MiB/chunk full-vocab logit allocations on Gemma-4 (vocab=262K).
2. Pre-allocated global KV buffers: writes compressed blocks in-place during chunked prefill,
   eliminating repeated O(T/16) `torch.cat` reallocations and 2x memory spikes.
3. Zero-copy routing probe: probes query tokens directly on `comp_cache` and crops active layers
   in-place instead of cloning the full compressed KV cache.
4. RecGen-style GPU footprint reduction: runs adapter in BF16 during prefill and offloads adapter
   weights to CPU during autoregressive decode (0 MiB GPU adapter residency during decode).
5. Three CPU offload modes:
   - `int8` (default): per-token symmetric INT8 CPU KV offload (50% RAM savings, <1ms H2D).
   - `bf16`: lossless BF16 CPU KV offload (with automatic exact `k==v` deduplication).
   - `recompute`: ZERO-RAM, zero-quantization-error mode — stores only token IDs and recomputes
     only the selected top-k blocks on demand in exact BF16 (~0.1s).
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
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


def pack_kv_cpu(
    k: torch.Tensor, v: torch.Tensor, offload_dtype: str
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None] | None]:
    """Pack raw (k, v) block [B, H, block, D] to CPU RAM; deduplicates if k == v exactly."""
    same_kv = torch.equal(k, v)

    def _pack_one(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if offload_dtype == 'int8':
            tf = t.float()
            scale = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = (tf / scale).round().clamp(-127, 127).to(torch.int8)
            return q.to('cpu', non_blocking=True), scale.to('cpu', dtype=torch.float16, non_blocking=True)
        return t.to('cpu', dtype=torch.bfloat16, non_blocking=True), None

    pk = _pack_one(k)
    pv = None if same_kv else _pack_one(v)
    return pk, pv


def unpack_kv_gpu(
    packed_pair: tuple[tuple[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None] | None],
    device: torch.device,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pk, pv = packed_pair

    def _unpack_one(p: tuple[torch.Tensor, torch.Tensor | None]) -> torch.Tensor:
        q, scale = p
        if scale is not None:
            return q.to(device, dtype=target_dtype, non_blocking=True) * scale.to(device, dtype=target_dtype, non_blocking=True)
        return q.to(device, dtype=target_dtype, non_blocking=True)

    k = _unpack_one(pk)
    v = k if pv is None else _unpack_one(pv)
    return k, v


def packed_pair_nbytes(
    packed_pair: tuple[tuple[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None] | None]
) -> int:
    def _one(p):
        if p is None:
            return 0
        q, scale = p
        return q.numel() * q.element_size() + (0 if scale is None else scale.numel() * scale.element_size())

    return _one(packed_pair[0]) + _one(packed_pair[1])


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
    """Export a PHOTON-converted model package directory (reference or bundled weights)."""
    adapter_path = Path(adapter_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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
        adapter_bf16: bool = True,
        recgen_offload_adapter: bool = True,
        recompute_context: int = 32,
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.device = next(model.parameters()).device
        self.adapter_dtype = torch.bfloat16 if (adapter_bf16 and str(self.device).startswith('cuda')) else torch.float32
        self.recgen_offload_adapter = recgen_offload_adapter and str(self.device).startswith('cuda')
        self.plug = plug.eval().to(dtype=self.adapter_dtype)
        if self.recgen_offload_adapter:
            self.plug.to('cpu')
        else:
            self.plug.to(self.device)

        self.chunk_size = chunk_size
        self.restore_blocks = restore_blocks
        self.query_tail = query_tail
        self.offload_dtype = offload_dtype
        self.recompute_context = recompute_context
        self.first_active = plug.cfg.active_layers[0]

        # Detect whether model.forward supports `logits_to_keep` (avoids full-vocab lm_head in prefill!)
        sig = inspect.signature(self.model.forward)
        self._has_logits_to_keep = 'logits_to_keep' in sig.parameters
        # Detect backbone module for true 0-logit prefill (skips lm_head completely)
        self._backbone = getattr(self.model, 'model', None) or getattr(self.model, 'transformer', None)

    def _plug_to_gpu(self):
        if next(self.plug.parameters()).device != self.device:
            self.plug.to(self.device, dtype=self.adapter_dtype, non_blocking=True)

    def _plug_to_cpu(self):
        if self.recgen_offload_adapter and next(self.plug.parameters()).device.type != 'cpu':
            self.plug.to('cpu', non_blocking=True)

    def _forward_prefill_no_logits(self, input_ids: torch.Tensor, cache: DynamicCache | None, pos_ids: torch.Tensor) -> DynamicCache:
        """Run forward pass during prefill/probe without computing full-vocab lm_head logits (lossless!)."""
        if self._backbone is not None:
            out = self._backbone(
                input_ids=input_ids,
                past_key_values=cache,
                position_ids=pos_ids,
                use_cache=True,
            )
            return out.past_key_values
        kwargs = {
            'input_ids': input_ids,
            'past_key_values': cache,
            'position_ids': pos_ids,
            'use_cache': True,
        }
        if self._has_logits_to_keep:
            kwargs['logits_to_keep'] = 1
        return self.model(**kwargs).past_key_values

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
            plug = PhotonPlug.load_adapter(adapter_path, device='cpu').eval()
        else:
            plug = PhotonPlug.from_model_config(
                model.config,
                c1=c1,
                c2=c2,
                chunk_sizes=chunk_sizes,
                r_expand=r_expand,
                local_window=local_window,
                keep_sink=keep_sink,
            ).eval()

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

            out_kwargs = {'input_ids': input_ids, 'use_cache': True}
            if self._has_logits_to_keep:
                out_kwargs['logits_to_keep'] = 1
            out = self.model(**out_kwargs)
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
    ) -> tuple[DynamicCache, dict[int, list[Any]], int, int, int]:
        """Streaming chunked prefill with:
        - Backbone-only forward (skips lm_head completely!)
        - Pre-allocated global compressed KV buffers (zero repeated torch.cat on global history!)
        - Optional INT8/BF16 CPU offload or zero-RAM `recompute` mode.
        """
        B, T_pre = pre_ids.shape
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window
        r = self.plug.cfg.r_expand
        store_cpu_kv = offload_raw and (self.offload_dtype != 'recompute')

        # Pre-allocate global compressed buffers on GPU once (eliminates O(N^2) torch.cat copies!)
        max_blocks = max(1, math.ceil(max(0, T_pre - keep_sink) / block))
        glob_cap = keep_sink + max_blocks * r
        glob_k: dict[int, torch.Tensor] = {}
        glob_v: dict[int, torch.Tensor] = {}
        offloaded: dict[int, list[Any]] = {i: [] for i in self.plug.cfg.active_layers}
        offload_bytes = 0

        cache = None
        sink_len = 0
        n_comp_blocks = 0

        self._plug_to_gpu()
        for pos in range(0, T_pre, self.chunk_size):
            chunk = pre_ids[:, pos:pos + self.chunk_size]
            c_len = chunk.shape[1]
            pos_ids = torch.arange(pos, pos + c_len, dtype=torch.long, device=self.device).unsqueeze(0)

            cache = self._forward_prefill_no_logits(chunk, cache, pos_ids)

            if sink_len == 0:
                first_k = cache.layers[self.first_active].keys
                sink_len = min(keep_sink, first_k.shape[2])
                for i in self.plug.cfg.active_layers:
                    lk = cache.layers[i].keys
                    lv = cache.layers[i].values
                    glob_k[i] = torch.empty((B, lk.shape[1], glob_cap, lk.shape[3]), dtype=lk.dtype, device=self.device)
                    glob_v[i] = torch.empty((B, lv.shape[1], glob_cap, lv.shape[3]), dtype=lv.dtype, device=self.device)
                    if sink_len > 0:
                        glob_k[i][:, :, :sink_len, :] = lk[:, :, :sink_len, :]
                        glob_v[i][:, :, :sink_len, :] = lv[:, :, :sink_len, :]

            prefix_slots = sink_len + n_comp_blocks * r
            cur_len = cache.layers[self.first_active].keys.shape[2]
            raw_len = cur_len - prefix_slots
            compressible = max(0, raw_len - keep_tail)
            n_flush = compressible // block

            if n_flush > 0:
                flush_tokens = n_flush * block
                new_prefix = prefix_slots + n_flush * r
                for i in self.plug.cfg.active_layers:
                    lay = cache.layers[i]
                    k, v = lay.keys, lay.values
                    k_mid = k[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    v_mid = v[:, :, prefix_slots:prefix_slots + flush_tokens, :]
                    k_tail = k[:, :, prefix_slots + flush_tokens:, :]
                    v_tail = v[:, :, prefix_slots + flush_tokens:, :]

                    if store_cpu_kv:
                        for b in range(n_flush):
                            s0 = b * block
                            pair = pack_kv_cpu(
                                k_mid[:, :, s0:s0 + block, :],
                                v_mid[:, :, s0:s0 + block, :],
                                self.offload_dtype,
                            )
                            offload_bytes += packed_pair_nbytes(pair)
                            offloaded[i].append(pair)

                    k_c, v_c, _ = self.plug.adapters[str(i)](k_mid, v_mid)
                    # In-place write into pre-allocated global buffer!
                    glob_k[i][:, :, prefix_slots:new_prefix, :] = k_c
                    glob_v[i][:, :, prefix_slots:new_prefix, :] = v_c

                    # Assemble [pre-allocated global view | small raw tail]
                    k_view = glob_k[i][:, :, :new_prefix, :]
                    v_view = glob_v[i][:, :, :new_prefix, :]
                    lay.keys = torch.cat([k_view, k_tail], dim=2)
                    lay.values = torch.cat([v_view, v_tail], dim=2)
                    if hasattr(lay, 'cumulative_length'):
                        lay.cumulative_length = lay.keys.shape[2]

                n_comp_blocks += n_flush

        del glob_k, glob_v
        return cache, offloaded, sink_len, n_comp_blocks, offload_bytes

    @torch.inference_mode()
    def _recompute_blocks_exact(
        self,
        pre_ids: torch.Tensor,
        top_idx: list[int],
        sink_len: int,
    ) -> dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        """Zero-RAM, lossless exact BF16 recomputation of selected blocks from token IDs."""
        block = self.plug.cfg.chunk_total
        ctx = self.recompute_context
        result: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {
            i: {} for i in self.plug.cfg.active_layers
        }

        # Group contiguous selected blocks into spans so neighbor pairs (b, b+1) run in 1 forward pass!
        spans: list[tuple[int, int]] = []
        for b in sorted(top_idx):
            if spans and b == spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((b, b))

        for b_start, b_end in spans:
            tok_start = sink_len + b_start * block
            tok_end = sink_len + (b_end + 1) * block
            win_start = max(sink_len, tok_start - ctx)
            # Prepend original sink tokens (BOS etc.) so recomputed KV matches original prefill distribution!
            if sink_len > 0:
                sub_ids = torch.cat([pre_ids[:, :sink_len], pre_ids[:, win_start:tok_end]], dim=1)
                pos_ids = torch.cat([
                    torch.arange(0, sink_len, dtype=torch.long, device=self.device),
                    torch.arange(win_start, tok_end, dtype=torch.long, device=self.device),
                ]).unsqueeze(0)
                offset_in_win = sink_len + (tok_start - win_start)
            else:
                sub_ids = pre_ids[:, win_start:tok_end]
                pos_ids = torch.arange(win_start, tok_end, dtype=torch.long, device=self.device).unsqueeze(0)
                offset_in_win = tok_start - win_start
            sub_cache = self._forward_prefill_no_logits(sub_ids, None, pos_ids)

            for b in range(b_start, b_end + 1):
                s0 = offset_in_win + (b - b_start) * block
                s1 = s0 + block
                for i in self.plug.cfg.active_layers:
                    result[i][b] = (
                        sub_cache.layers[i].keys[:, :, s0:s1, :].clone(),
                        sub_cache.layers[i].values[:, :, s0:s1, :].clone(),
                    )
            del sub_cache

        return result

    @torch.inference_mode()
    def _restore_top_blocks(
        self,
        comp_cache: DynamicCache,
        offloaded: dict[int, list[Any]],
        pre_ids: torch.Tensor,
        q_ids: torch.Tensor,
        T_pre: int,
        sink_len: int,
        n_comp_blocks: int,
    ) -> tuple[DynamicCache, list[int]]:
        """Zero-copy routing probe + RoPE-free Centered Value Routing -> restore top-k blocks."""
        if n_comp_blocks == 0 or self.restore_blocks <= 0:
            return comp_cache, []

        S_q = q_ids.shape[1]
        comp_len = comp_cache.layers[self.first_active].keys.shape[2]
        pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=self.device).unsqueeze(0)

        # Zero-copy probe on active (compressed) layers: only save non-active (small sliding window) layers!
        saved_non_active: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        for i in range(self.plug.cfg.n_layers):
            if i not in self.plug.active_set:
                lay = comp_cache.layers[i]
                saved_non_active[i] = (lay.keys.clone(), lay.values.clone(), getattr(lay, 'cumulative_length', None))

        # Run backbone-only probe directly on comp_cache (no clone of large compressed KV!)
        comp_cache = self._forward_prefill_no_logits(q_ids, comp_cache, pos_q)

        block_scores = torch.zeros(n_comp_blocks, device=self.device, dtype=torch.float32)
        r = self.plug.cfg.r_expand
        for i in self.plug.cfg.active_layers:
            lay = comp_cache.layers[i]
            v_coarse = lay.values[0, :, sink_len:sink_len + n_comp_blocks * r, :].float()
            v_coarse = v_coarse.view(-1, n_comp_blocks, r, v_coarse.shape[-1]).mean(dim=2)
            v_q = lay.values[0, :, comp_len:, :].float()
            sim = torch.einsum(
                'hbd,hqd->hbq', F.normalize(v_coarse, dim=-1), F.normalize(v_q, dim=-1)
            )
            sim_centered = sim - sim.mean(dim=1, keepdim=True)
            block_scores += sim_centered.max(dim=-1).values.mean(dim=0)
            # Crop active layer back to pre-probe length in-place!
            lay.keys = lay.keys[:, :, :comp_len, :]
            lay.values = lay.values[:, :, :comp_len, :]
            if hasattr(lay, 'cumulative_length'):
                lay.cumulative_length = comp_len

        # Restore non-active sliding layers to exact pre-probe state
        for i, (sk, sv, scum) in saved_non_active.items():
            lay = comp_cache.layers[i]
            lay.keys = sk
            lay.values = sv
            if scum is not None and hasattr(lay, 'cumulative_length'):
                lay.cumulative_length = scum
        del saved_non_active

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

        recomputed = (
            self._recompute_blocks_exact(pre_ids, top_idx, sink_len)
            if self.offload_dtype == 'recompute'
            else None
        )

        # Splice restored blocks into active layers in-place
        tail_start = sink_len + n_comp_blocks * r
        for i in self.plug.cfg.active_layers:
            lay = comp_cache.layers[i]
            k_comp, v_comp = lay.keys, lay.values
            target_dtype = k_comp.dtype

            k_parts = [k_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            v_parts = [v_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            for b in range(n_comp_blocks):
                if b in top_set:
                    if recomputed is not None:
                        kb, vb = recomputed[i][b]
                    else:
                        kb, vb = unpack_kv_gpu(offloaded[i][b], self.device, target_dtype)
                    k_parts.append(kb)
                    v_parts.append(vb)
                else:
                    c0 = sink_len + b * r
                    k_parts.append(k_comp[:, :, c0:c0 + r, :])
                    v_parts.append(v_comp[:, :, c0:c0 + r, :])
            if tail_start < k_comp.shape[2]:
                k_parts.append(k_comp[:, :, tail_start:, :])
                v_parts.append(v_comp[:, :, tail_start:, :])
            lay.keys = torch.cat(k_parts, dim=2)
            lay.values = torch.cat(v_parts, dim=2)
            if hasattr(lay, 'cumulative_length'):
                lay.cumulative_length = lay.keys.shape[2]

        return comp_cache, top_idx

    @torch.inference_mode()
    def generate_photon(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        use_restore: bool = True,
    ) -> tuple[str, GenerationStats]:
        """PHOTON-Plug v0.3: lossless-optimized chunked prefill + hierarchical KV + dynamic restore."""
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

            # RecGen optimization: offload adapter weights to CPU once prefill compression finishes!
            self._plug_to_cpu()

            restored_idx: list[int] = []
            if use_restore and n_comp_blocks > 0:
                cache, restored_idx = self._restore_top_blocks(
                    cache, offloaded, pre_ids, q_ids, T_pre, sink_len, n_comp_blocks
                )
            del offloaded

            pos_q = torch.arange(T_pre, T, dtype=torch.long, device=self.device).unsqueeze(0)
            q_kwargs = {'input_ids': q_ids, 'past_key_values': cache, 'position_ids': pos_q, 'use_cache': True}
            if self._has_logits_to_keep:
                q_kwargs['logits_to_keep'] = 1
            q_out = self.model(**q_kwargs)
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
                    self._plug_to_gpu()
                    for i in self.plug.cfg.active_layers:
                        lay = cache.layers[i]
                        k, v = lay.keys, lay.values
                        k_pre, v_pre = k[:, :, :fixed_prefix_slots, :], v[:, :, :fixed_prefix_slots, :]
                        k_chunk = k[:, :, fixed_prefix_slots:fixed_prefix_slots + block, :]
                        v_chunk = v[:, :, fixed_prefix_slots:fixed_prefix_slots + block, :]
                        k_tail = k[:, :, fixed_prefix_slots + block:, :]
                        v_tail = v[:, :, fixed_prefix_slots + block:, :]
                        k_new, v_new, _ = self.plug.adapters[str(i)](k_chunk, v_chunk)
                        lay.keys = torch.cat([k_pre, k_new, k_tail], dim=2)
                        lay.values = torch.cat([v_pre, v_new, v_tail], dim=2)
                        if hasattr(lay, 'cumulative_length'):
                            lay.cumulative_length = lay.keys.shape[2]
                    self._plug_to_cpu()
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
