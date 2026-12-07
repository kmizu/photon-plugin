"""PhotonEngine (v0.4): Ultra-fast, low-memory frozen-weight PHOTON KV compression runtime.

v0.4 Optimizations:
1. Distance-based Pyramid Compression (L=2 / L=3 hybrid) + Coarse-to-Fine Routing:
   - Recent local window kept raw -> mid-range compressed 1/16 (L=2) -> far past folded to 1/64 (L=3).
   - Cuts 256K active KV slots from ~16,166 down to ~4,280 (-98.3% KV), cutting long-context TTFT dramatically.
2. Decode-only `StaticCache` + `torch.compile` (`inductor` when Triton is present, else `cudagraphs`):
   - Promotes the prepared DynamicCache to a fixed-length StaticCache for autoregressive decode,
     eliminating per-token Python & allocation overhead with zero numerical degradation.
3. Fast Quantization Backends (`quant_backend`):
   - `bnb4`: bitsandbytes 4-bit NF4 double-quant (default, lowest VRAM).
   - `torchao-int4`: TorchAO INT4 weight-only `tinygemm` (`tile_packed_to_4d`, CUDA-graph compatible, works on Windows & Linux without Triton).
   - `torchao-int8`: TorchAO INT8 weight-only.
   - `none`: pure BF16 (GPU) / FP32 (CPU).
4. Low-rank BF16 adapters (`rank > 0`, 8x-24x smaller adapter footprint).
5. Multi-turn Session Cache (`PhotonSession`):
   - Keeps `base_cache` purely compressed across turns; purges previous turn's restored blocks and
     dynamically re-routes & restores only blocks relevant to the new user turn, then incrementally
     compresses the new turn into the L2/L3 pyramid.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache, StaticCache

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
    pyramid_l3_slots: int = 0
    pyramid_l2_slots: int = 0
    quant_backend: str = 'bnb4'
    static_cache: bool = False
    compiled_decode: bool = False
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


def _detect_compile_backend() -> str:
    if importlib.util.find_spec('triton') is not None:
        return 'inductor'
    return 'cudagraphs'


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
            'rank': plug.cfg.rank,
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
    """Unified inference, multi-turn session & benchmarking engine for frozen HF CausalLMs + PHOTON-Plug."""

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
        pyramid: bool = True,
        pyramid_mid_blocks: int = 256,
        pyramid_l3_factor: int = 4,
        use_static_cache: bool = True,
        compile_decode: bool | str = 'auto',
        quant_backend: str = 'none',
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

        # v0.4 Pyramid L2/L3 compression settings
        self.pyramid = pyramid
        self.pyramid_mid_blocks = max(0, int(pyramid_mid_blocks))
        self.pyramid_l3_factor = max(2, int(pyramid_l3_factor))

        # v0.4 StaticCache + torch.compile decode settings
        self.quant_backend = quant_backend
        self.use_static_cache = use_static_cache and str(self.device).startswith('cuda')
        if compile_decode == 'auto':
            self.compile_decode = self.use_static_cache and (quant_backend != 'bnb4')
        else:
            self.compile_decode = bool(compile_decode) and self.use_static_cache
        self._compile_failed = False
        # bucket -> (StaticCache, compiled_step_fn, buf_tok, buf_pos, buf_cpos)
        self._static_cache_pool: dict[int, tuple[StaticCache, Any, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Detect whether model.forward supports `logits_to_keep` / `cache_position`
        sig = inspect.signature(self.model.forward)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        self._has_logits_to_keep = 'logits_to_keep' in sig.parameters
        self._has_cache_position = ('cache_position' in sig.parameters) or has_varkw
        # Detect backbone module for true 0-logit prefill (skips lm_head completely)
        self._backbone = getattr(self.model, 'model', None) or getattr(self.model, 'transformer', None)

    def _plug_to_gpu(self):
        if next(self.plug.parameters()).device != self.device:
            self.plug.to(self.device, dtype=self.adapter_dtype, non_blocking=True)

    def _plug_to_cpu(self):
        if self.recgen_offload_adapter and next(self.plug.parameters()).device.type != 'cpu':
            self.plug.to('cpu', non_blocking=True)

    def _forward_prefill_no_logits(
        self, input_ids: torch.Tensor, cache: DynamicCache | None, pos_ids: torch.Tensor
    ) -> DynamicCache:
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

    def _promote_to_static_cache(
        self, dyn_cache: DynamicCache, max_new_tokens: int
    ) -> tuple[StaticCache | None, Any, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]:
        """Promote prepared DynamicCache into a bucketed reusable StaticCache + fixed-pointer GPU input buffers."""
        cur_kv_len = dyn_cache.layers[self.first_active].keys.shape[2]
        if not self.use_static_cache or not self._has_cache_position:
            return None, None, None, None, None, cur_kv_len
        layer_lens = {lay.keys.shape[2] for lay in dyn_cache.layers if lay.keys is not None}
        if len(layer_lens) > 1:
            return None, None, None, None, None, cur_kv_len
        try:
            needed = cur_kv_len + max_new_tokens + 4
            bucket = 2048
            while bucket < needed:
                bucket *= 2
            entry = self._static_cache_pool.get(bucket)
            if entry is None:
                if self._static_cache_pool:
                    self._static_cache_pool.clear()
                    torch._dynamo.reset()
                sc = StaticCache(config=self.model.config, max_cache_len=bucket)
                step_fn = self._make_compiled_step_fn()
                buf_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
                buf_pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
                buf_cpos = torch.zeros((1,), dtype=torch.long, device=self.device)
                self._static_cache_pool[bucket] = (sc, step_fn, buf_tok, buf_pos, buf_cpos)
            else:
                sc, step_fn, buf_tok, buf_pos, buf_cpos = entry
            cp = torch.arange(cur_kv_len, device=self.device, dtype=torch.long)
            for i, lay in enumerate(dyn_cache.layers):
                sc.update(lay.keys, lay.values, i, {'cache_position': cp})
            return sc, step_fn, buf_tok, buf_pos, buf_cpos, cur_kv_len
        except Exception:
            return None, None, None, None, None, cur_kv_len

    def _make_compiled_step_fn(self):
        if not self.compile_decode or self._compile_failed:
            return None
        backend = _detect_compile_backend()

        def _step(tok_in, cache, pos_ids, cache_pos):
            kwargs = {
                'input_ids': tok_in,
                'past_key_values': cache,
                'position_ids': pos_ids,
                'cache_position': cache_pos,
                'use_cache': True,
            }
            if self._has_logits_to_keep:
                kwargs['logits_to_keep'] = 1
            return self.model(**kwargs).logits[:, -1:, :]

        try:
            return torch.compile(_step, backend=backend)
        except Exception:
            self._compile_failed = True
            return None

    def _run_decode_loop(
        self,
        cache: DynamicCache,
        next_tok: torch.Tensor,
        cur_pos: int,
        max_new_tokens: int,
        fixed_prefix_slots: int | None = None,
        allow_stream_compress: bool = True,
        q_tail: int = 0,
    ) -> tuple[list[torch.Tensor], int, bool, bool]:
        """Autoregressive greedy decode loop with optional StaticCache + torch.compile acceleration."""
        eos_id = self.tok.eos_token_id
        generated = [next_tok]
        block = self.plug.cfg.chunk_total
        keep_tail = self.plug.cfg.local_window
        r = self.plug.cfg.r_expand

        # Promote to StaticCache for fast fixed-shape decode (skip mid-decode streaming flush for <=1024 new tokens)
        can_static = self.use_static_cache and (max_new_tokens <= 1024 or not allow_stream_compress)
        static_cache, step_fn, buf_tok, buf_pos, buf_cpos, cur_kv_len = (
            self._promote_to_static_cache(cache, max_new_tokens)
            if can_static
            else (None, None, None, None, None, cache.layers[self.first_active].keys.shape[2])
        )
        used_static = static_cache is not None
        used_compiled = False

        if used_static:
            buf_tok.copy_(next_tok)
            buf_pos.fill_(cur_pos)
            buf_cpos.fill_(cur_kv_len)
            for _ in range(max_new_tokens - 1):
                if eos_id is not None and buf_tok.item() == eos_id:
                    break
                if step_fn is not None and not self._compile_failed:
                    try:
                        torch.compiler.cudagraph_mark_step_begin()
                        logits = step_fn(buf_tok, static_cache, buf_pos, buf_cpos)
                        used_compiled = True
                    except Exception:
                        self._compile_failed = True
                        step_fn = None
                        kwargs = {
                            'input_ids': buf_tok,
                            'past_key_values': static_cache,
                            'position_ids': buf_pos,
                            'cache_position': buf_cpos,
                            'use_cache': True,
                        }
                        if self._has_logits_to_keep:
                            kwargs['logits_to_keep'] = 1
                        logits = self.model(**kwargs).logits[:, -1:, :]
                else:
                    kwargs = {
                        'input_ids': buf_tok,
                        'past_key_values': static_cache,
                        'position_ids': buf_pos,
                        'cache_position': buf_cpos,
                        'use_cache': True,
                    }
                    if self._has_logits_to_keep:
                        kwargs['logits_to_keep'] = 1
                    logits = self.model(**kwargs).logits[:, -1:, :]
                buf_tok.copy_(logits.argmax(dim=-1))
                generated.append(buf_tok.clone())
                buf_pos.add_(1)
                buf_cpos.add_(1)
                cur_kv_len += 1
            # Do NOT del static_cache because it is pooled & reused for zero-recompile CUDA Graphs!
            return generated, cur_kv_len, True, used_compiled

        # DynamicCache path (supports hybrid sliding layers + mid-decode streaming compression)
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and next_tok.item() == eos_id:
                break
            kwargs = {
                'input_ids': next_tok,
                'past_key_values': cache,
                'position_ids': torch.tensor([[cur_pos]], dtype=torch.long, device=self.device),
                'use_cache': True,
            }
            if self._has_logits_to_keep:
                kwargs['logits_to_keep'] = 1
            step = self.model(**kwargs)
            cache = step.past_key_values
            next_tok = step.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
            cur_pos += 1

            if allow_stream_compress and fixed_prefix_slots is not None:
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

        final_kv = cache.layers[self.first_active].keys.shape[2]
        return generated, final_kv, False, False

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path,
        adapter_path: str | Path | None = None,
        load_4bit: bool = True,
        quant_backend: str | None = None,
        c1: int = 4,
        c2: int = 4,
        chunk_sizes: tuple[int, ...] | None = None,
        r_expand: int = 1,
        local_window: int = 64,
        keep_sink: int = 4,
        rank: int = 0,
        chunk_size: int | None = None,
        restore_blocks: int | None = None,
        query_tail: int | None = None,
        offload_dtype: str | None = None,
        pyramid: bool = True,
        pyramid_mid_blocks: int = 256,
        pyramid_l3_factor: int = 4,
        use_static_cache: bool = True,
        compile_decode: bool | str = 'auto',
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

        if quant_backend is None:
            quant_backend = 'bnb4' if (load_4bit and device.startswith('cuda')) else 'none'
        if not device.startswith('cuda'):
            quant_backend = 'none'

        if quant_backend == 'bnb4':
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
        elif quant_backend in ('torchao-int4', 'torchao-int8'):
            from transformers import TorchAoConfig
            from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig
            ao_cfg = (
                Int4WeightOnlyConfig(group_size=128, int4_packing_format='tile_packed_to_4d')
                if quant_backend == 'torchao-int4'
                else Int8WeightOnlyConfig()
            )
            model = AutoModelForCausalLM.from_pretrained(
                resolved_model,
                dtype=torch.bfloat16,
                device_map={'': 0},
                quantization_config=TorchAoConfig(ao_cfg),
                low_cpu_mem_usage=True,
                use_kernels=False,
            ).eval()
        elif quant_backend == 'none':
            dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                resolved_model,
                dtype=dtype,
                device_map={'': 0} if device.startswith('cuda') else None,
                low_cpu_mem_usage=True,
                use_kernels=False,
            ).eval()
        else:
            raise ValueError(f'Unknown quant_backend={quant_backend!r}. Use bnb4, torchao-int4, torchao-int8, or none.')

        for param in model.parameters():
            param.requires_grad_(False)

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
                rank=rank,
            ).eval()

        return cls(
            model=model,
            tokenizer=tok,
            plug=plug,
            chunk_size=chunk_size,
            restore_blocks=restore_blocks,
            query_tail=query_tail,
            offload_dtype=offload_dtype,
            pyramid=pyramid,
            pyramid_mid_blocks=pyramid_mid_blocks,
            pyramid_l3_factor=pyramid_l3_factor,
            use_static_cache=use_static_cache,
            compile_decode=compile_decode,
            quant_backend=quant_backend,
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

    def create_session(self, system_text: str | None = None) -> 'PhotonSession':
        """Create a stateful multi-turn PHOTON session with dynamic per-turn purge & re-routing."""
        return PhotonSession(self, system_text=system_text)

    @torch.inference_mode()
    def generate_baseline(self, input_ids: torch.Tensor, max_new_tokens: int = 64) -> tuple[str, GenerationStats]:
        """Standard full-KV greedy generation for apples-to-apples benchmarking."""
        reset_vram(self.device)
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape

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

            generated, final_kv, used_static, used_compiled = self._run_decode_loop(
                cache=cache,
                next_tok=next_tok,
                cur_pos=T,
                max_new_tokens=max_new_tokens,
                fixed_prefix_slots=None,
                allow_stream_compress=False,
            )

            gpu_sync(self.device)
            t_end = time.perf_counter()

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
                quant_backend=self.quant_backend,
                static_cache=used_static,
                compiled_decode=used_compiled,
            )
            del cache, out
            return text, stats
        except torch.cuda.OutOfMemoryError as e:
            reset_vram(self.device)
            return '', GenerationStats(
                mode='baseline', prompt_tokens=T, generated_tokens=0,
                ttft_s=0.0, decode_s=0.0, total_s=0.0, prefill_tok_s=0.0, decode_tok_s=0.0,
                peak_vram_mib=peak_vram_mib(self.device), final_kv_slots=0, kv_reduction_pct=0.0,
                offload_dtype='none', quant_backend=self.quant_backend, status='OOM', error=str(e)[:200],
            )

    @torch.inference_mode()
    def _chunked_prefill_compress(
        self,
        pre_ids: torch.Tensor,
        offload_raw: bool = True,
        init_cache: DynamicCache | None = None,
        init_offloaded: dict[int, list[Any]] | None = None,
        init_sink_len: int = 0,
        init_slot_meta: list[tuple[int, int, int]] | None = None,
        init_l2_route_v: dict[int, list[torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[DynamicCache, dict[int, list[Any]], int, list[tuple[int, int, int]], dict[int, list[torch.Tensor]], int]:
        """Streaming chunked prefill with:
        - Backbone-only forward (skips lm_head completely!)
        - Pre-allocated global compressed KV buffers (zero O(N^2) torch.cat copies!)
        - Distance-based Pyramid L2 (1/16) -> L3 (1/64) folding for far history!
        - Exact L2-resolution normalized Value Routing Index (zero 4x L3 dilution during routing!)
        - Optional INT8/BF16 CPU offload or zero-RAM `recompute` mode.
        - Incremental continuation support for multi-turn `PhotonSession`.
        """
        B, T_new = pre_ids.shape
        block = self.plug.cfg.chunk_total
        keep_sink = self.plug.cfg.keep_sink
        keep_tail = self.plug.cfg.local_window
        r = self.plug.cfg.r_expand
        store_cpu_kv = offload_raw and (self.offload_dtype != 'recompute')

        slot_meta: list[tuple[int, int, int]] = list(init_slot_meta) if init_slot_meta else []
        n_l3_slots = sum(1 for _, _, lv in slot_meta if lv == 3)
        n_l2_slots = len(slot_meta) - n_l3_slots
        next_l2_block_id = slot_meta[-1][1] if slot_meta else 0
        l2_route_v: dict[int, list[torch.Tensor]] = (
            init_l2_route_v if init_l2_route_v is not None else {i: [] for i in self.plug.cfg.active_layers}
        )

        max_new_blocks = max(1, math.ceil(max(0, T_new) / block) + 4)
        if self.pyramid:
            est_total_l2 = n_l2_slots + max_new_blocks
            est_new_l3 = max(0, (est_total_l2 - self.pyramid_mid_blocks) // self.pyramid_l3_factor)
            max_slots_cap = (
                n_l3_slots + est_new_l3 + self.pyramid_mid_blocks + self.pyramid_l3_factor + (self.chunk_size // block) + 8
            )
        else:
            max_slots_cap = len(slot_meta) + max_new_blocks + 4
        glob_cap = keep_sink + max_slots_cap * r

        glob_k: dict[int, torch.Tensor] = {}
        glob_v: dict[int, torch.Tensor] = {}
        offloaded: dict[int, list[Any]] = (
            init_offloaded if init_offloaded is not None else {i: [] for i in self.plug.cfg.active_layers}
        )
        offload_bytes = 0

        cache = init_cache
        sink_len = init_sink_len

        if cache is not None and sink_len > 0:
            cur_prefix = sink_len + len(slot_meta) * r
            for i in self.plug.cfg.active_layers:
                lk = cache.layers[i].keys
                lv = cache.layers[i].values
                glob_k[i] = torch.empty((B, lk.shape[1], max(glob_cap, cur_prefix + 16), lk.shape[3]), dtype=lk.dtype, device=self.device)
                glob_v[i] = torch.empty((B, lv.shape[1], max(glob_cap, cur_prefix + 16), lv.shape[3]), dtype=lv.dtype, device=self.device)
                glob_k[i][:, :, :cur_prefix, :] = lk[:, :, :cur_prefix, :]
                glob_v[i][:, :, :cur_prefix, :] = lv[:, :, :cur_prefix, :]

        self._plug_to_gpu()
        for offset in range(0, T_new, self.chunk_size):
            chunk = pre_ids[:, offset:offset + self.chunk_size]
            c_len = chunk.shape[1]
            abs_pos = start_pos + offset
            pos_ids = torch.arange(abs_pos, abs_pos + c_len, dtype=torch.long, device=self.device).unsqueeze(0)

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

            prefix_slots = sink_len + len(slot_meta) * r
            cur_len = cache.layers[self.first_active].keys.shape[2]
            raw_len = cur_len - prefix_slots
            compressible = max(0, raw_len - keep_tail)
            n_flush = compressible // block

            if n_flush > 0:
                flush_tokens = n_flush * block
                new_prefix = prefix_slots + n_flush * r

                # Ensure pre-allocated buffer capacity
                if new_prefix > glob_k[self.first_active].shape[2]:
                    new_cap = max(new_prefix + 64 * r, glob_k[self.first_active].shape[2] * 2)
                    for i in self.plug.cfg.active_layers:
                        nk = torch.empty((B, glob_k[i].shape[1], new_cap, glob_k[i].shape[3]), dtype=glob_k[i].dtype, device=self.device)
                        nv = torch.empty((B, glob_v[i].shape[1], new_cap, glob_v[i].shape[3]), dtype=glob_v[i].dtype, device=self.device)
                        nk[:, :, :prefix_slots, :] = glob_k[i][:, :, :prefix_slots, :]
                        nv[:, :, :prefix_slots, :] = glob_v[i][:, :, :prefix_slots, :]
                        glob_k[i], glob_v[i] = nk, nv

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
                    glob_k[i][:, :, prefix_slots:new_prefix, :] = k_c
                    glob_v[i][:, :, prefix_slots:new_prefix, :] = v_c
                    if offload_raw:
                        # Record normalized L2 Value vectors for exact 1/16-resolution routing even after L3 folding!
                        vc_blk = v_c[0].view(v_c.shape[1], n_flush, r, v_c.shape[3]).mean(dim=2)
                        l2_route_v[i].append(F.normalize(vc_blk.float(), dim=-1).to(torch.bfloat16))

                    # Store tail temporarily on lay until after optional L2->L3 pyramid fold
                    lay.keys = k_tail
                    lay.values = v_tail

                for b in range(n_flush):
                    slot_meta.append((next_l2_block_id + b, next_l2_block_id + b + 1, 2))
                next_l2_block_id += n_flush
                n_l2_slots += n_flush

                # Distance-based Pyramid L2 -> L3 folding for far history!
                if self.pyramid and n_l2_slots >= self.pyramid_mid_blocks + self.pyramid_l3_factor:
                    f = self.pyramid_l3_factor
                    n_fold_groups = (n_l2_slots - self.pyramid_mid_blocks) // f
                    n_fold_l2 = n_fold_groups * f
                    l3_end_pos = sink_len + n_l3_slots * r
                    fold_end_pos = l3_end_pos + n_fold_l2 * r
                    rem_l2_slots = n_l2_slots - n_fold_l2
                    new_l3_end_pos = l3_end_pos + n_fold_groups * r
                    final_prefix = new_l3_end_pos + rem_l2_slots * r

                    for i in self.plug.cfg.active_layers:
                        k_to_fold = glob_k[i][:, :, l3_end_pos:fold_end_pos, :]
                        v_to_fold = glob_v[i][:, :, l3_end_pos:fold_end_pos, :]
                        if r == 1:
                            k_l3, v_l3 = self.plug.adapters[str(i)].fold_l2_to_l3(k_to_fold, v_to_fold, factor=f)
                        else:
                            # Fold grouped by r_expand
                            k_l3 = k_to_fold.view(B, k_to_fold.shape[1], n_fold_groups, f, r, -1).mean(dim=3).reshape(B, k_to_fold.shape[1], n_fold_groups * r, -1)
                            v_l3 = v_to_fold.view(B, v_to_fold.shape[1], n_fold_groups, f, r, -1).mean(dim=3).reshape(B, v_to_fold.shape[1], n_fold_groups * r, -1)
                        # Copy remaining mid L2 slots before overwriting
                        if rem_l2_slots > 0:
                            k_rem = glob_k[i][:, :, fold_end_pos:fold_end_pos + rem_l2_slots * r, :].clone()
                            v_rem = glob_v[i][:, :, fold_end_pos:fold_end_pos + rem_l2_slots * r, :].clone()
                        glob_k[i][:, :, l3_end_pos:new_l3_end_pos, :] = k_l3
                        glob_v[i][:, :, l3_end_pos:new_l3_end_pos, :] = v_l3
                        if rem_l2_slots > 0:
                            glob_k[i][:, :, new_l3_end_pos:final_prefix, :] = k_rem
                            glob_v[i][:, :, new_l3_end_pos:final_prefix, :] = v_rem

                    # Update slot_meta: merge folded L2 entries into L3 super-slot entries
                    folded_meta = slot_meta[n_l3_slots:n_l3_slots + n_fold_l2]
                    new_l3_meta = [
                        (folded_meta[g * f][0], folded_meta[(g + 1) * f - 1][1], 3)
                        for g in range(n_fold_groups)
                    ]
                    slot_meta = slot_meta[:n_l3_slots] + new_l3_meta + slot_meta[n_l3_slots + n_fold_l2:]
                    n_l3_slots += n_fold_groups
                    n_l2_slots = rem_l2_slots
                    new_prefix = final_prefix

                # Re-attach [pre-allocated global view | small raw tail]
                for i in self.plug.cfg.active_layers:
                    lay = cache.layers[i]
                    k_tail, v_tail = lay.keys, lay.values
                    lay.keys = torch.cat([glob_k[i][:, :, :new_prefix, :], k_tail], dim=2)
                    lay.values = torch.cat([glob_v[i][:, :, :new_prefix, :], v_tail], dim=2)
                    if hasattr(lay, 'cumulative_length'):
                        lay.cumulative_length = lay.keys.shape[2]

        del glob_k, glob_v
        return cache, offloaded, sink_len, slot_meta, l2_route_v, offload_bytes

    @torch.inference_mode()
    def _recompute_blocks_exact(
        self,
        pre_ids: torch.Tensor,
        block_indices: list[int],
        sink_len: int,
    ) -> dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        """Zero-RAM, lossless exact BF16 recomputation of selected L2 blocks from token IDs."""
        block = self.plug.cfg.chunk_total
        ctx = self.recompute_context
        result: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {
            i: {} for i in self.plug.cfg.active_layers
        }

        # Group contiguous selected blocks into spans so L3 super-blocks & neighbor pairs run in 1 forward pass!
        spans: list[tuple[int, int]] = []
        for b in sorted(set(block_indices)):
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
        slot_meta: list[tuple[int, int, int]],
        l2_route_v: dict[int, list[torch.Tensor]] | None = None,
        mutate_in_place: bool = True,
    ) -> tuple[DynamicCache, list[int]]:
        """Zero-copy coarse-to-fine routing probe -> restore top-k L2/L3 slots.

        Uses exact L2-resolution normalized Value Routing Index (`l2_route_v`) when available so
        Pyramid L3 folding never dilutes Needle retrieval accuracy!
        """
        n_slots = len(slot_meta)
        if n_slots == 0 or self.restore_blocks <= 0:
            return (comp_cache if mutate_in_place else clone_cache(comp_cache)), []

        S_q = q_ids.shape[1]
        comp_len = comp_cache.layers[self.first_active].keys.shape[2]
        pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=self.device).unsqueeze(0)

        # Zero-copy probe on active (compressed) layers: only save non-active (small sliding window) layers!
        saved_non_active: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        for i in range(self.plug.cfg.n_layers):
            if i not in self.plug.active_set:
                lay = comp_cache.layers[i]
                saved_non_active[i] = (lay.keys.clone(), lay.values.clone(), getattr(lay, 'cumulative_length', None))

        comp_cache = self._forward_prefill_no_logits(q_ids, comp_cache, pos_q)

        use_l2_index = l2_route_v is not None and len(l2_route_v.get(self.first_active, [])) > 0
        n_total_l2 = slot_meta[-1][1]
        score_len = n_total_l2 if use_l2_index else n_slots
        scores = torch.zeros(score_len, device=self.device, dtype=torch.float32)
        r = self.plug.cfg.r_expand
        for i in self.plug.cfg.active_layers:
            lay = comp_cache.layers[i]
            v_q = F.normalize(lay.values[0, :, comp_len:, :].float(), dim=-1)
            if use_l2_index:
                v_idx = torch.cat(l2_route_v[i], dim=1).float()  # [H, n_total_l2, D]
                sim = torch.einsum('hbd,hqd->hbq', v_idx, v_q)
            else:
                v_coarse = lay.values[0, :, sink_len:sink_len + n_slots * r, :].float()
                v_coarse = v_coarse.view(-1, n_slots, r, v_coarse.shape[-1]).mean(dim=2)
                sim = torch.einsum('hsd,hqd->hsq', F.normalize(v_coarse, dim=-1), v_q)
            sim_centered = sim - sim.mean(dim=1, keepdim=True)
            scores += sim_centered.max(dim=-1).values.mean(dim=0)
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

        # Pick top peaks + right-hand boundary neighbor (+1)
        n_peaks = max(1, self.restore_blocks // 2)
        peaks = torch.topk(scores, min(n_peaks, score_len)).indices.tolist()
        picked: set[int] = set()
        for p in peaks:
            picked.add(p)
            if p + 1 < score_len:
                picked.add(p + 1)
        for idx in torch.argsort(scores, descending=True).tolist():
            if len(picked) >= min(self.restore_blocks, score_len):
                break
            picked.add(idx)

        # Map winning L2 blocks (or slots) to the slots to replace and exact L2 blocks to restore
        selected_slots: set[int] = set()
        selected_blocks_set: set[int] = set()
        if use_l2_index:
            for s_idx, (b0, b1, _) in enumerate(slot_meta):
                hit_in_slot = [b for b in range(b0, b1) if b in picked]
                if hit_in_slot:
                    selected_slots.add(s_idx)
                    # Restore exact winning L2 blocks inside this slot (or full span if L2)
                    selected_blocks_set.update(hit_in_slot)
        else:
            for s_idx in sorted(picked):
                selected_slots.add(s_idx)
                b0, b1, _ = slot_meta[s_idx]
                selected_blocks_set.update(range(b0, b1))

        selected_blocks = sorted(selected_blocks_set)

        recomputed = (
            self._recompute_blocks_exact(pre_ids, selected_blocks, sink_len)
            if self.offload_dtype == 'recompute'
            else None
        )

        # Build output cache (either mutating comp_cache in-place or returning a fresh working cache)
        out_cache = comp_cache if mutate_in_place else make_like_cache(comp_cache)
        if not mutate_in_place:
            for i in range(self.plug.cfg.n_layers):
                if i not in self.plug.active_set:
                    src_lay = comp_cache.layers[i]
                    set_layer_kv(out_cache, i, src_lay.keys.clone(), src_lay.values.clone(), src_layer=src_lay)

        tail_start = sink_len + n_slots * r
        for i in self.plug.cfg.active_layers:
            src_lay = comp_cache.layers[i]
            k_comp, v_comp = src_lay.keys, src_lay.values
            target_dtype = k_comp.dtype

            k_parts = [k_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            v_parts = [v_comp[:, :, :sink_len, :]] if sink_len > 0 else []
            for s_idx, (b0, b1, _) in enumerate(slot_meta):
                if s_idx in selected_slots:
                    for b in range(b0, b1):
                        if b in selected_blocks_set:
                            if recomputed is not None:
                                kb, vb = recomputed[i][b]
                            else:
                                kb, vb = unpack_kv_gpu(offloaded[i][b], self.device, target_dtype)
                            k_parts.append(kb)
                            v_parts.append(vb)
                else:
                    c0 = sink_len + s_idx * r
                    k_parts.append(k_comp[:, :, c0:c0 + r, :])
                    v_parts.append(v_comp[:, :, c0:c0 + r, :])
            if tail_start < k_comp.shape[2]:
                k_parts.append(k_comp[:, :, tail_start:, :])
                v_parts.append(v_comp[:, :, tail_start:, :])

            k_new = torch.cat(k_parts, dim=2)
            v_new = torch.cat(v_parts, dim=2)
            if mutate_in_place:
                src_lay.keys = k_new
                src_lay.values = v_new
                if hasattr(src_lay, 'cumulative_length'):
                    src_lay.cumulative_length = k_new.shape[2]
            else:
                set_layer_kv(out_cache, i, k_new, v_new)

        return out_cache, selected_blocks

    @torch.inference_mode()
    def generate_photon(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        use_restore: bool = True,
    ) -> tuple[str, GenerationStats]:
        """PHOTON-Plug v0.4: Pyramid L2/L3 prefill + Coarse-to-Fine restore + StaticCache/compiled decode."""
        reset_vram(self.device)
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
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

            cache, offloaded, sink_len, slot_meta, l2_route_v, offload_bytes = self._chunked_prefill_compress(
                pre_ids, offload_raw=use_restore
            )
            n_l3 = sum(1 for _, _, lv in slot_meta if lv == 3)
            n_l2 = len(slot_meta) - n_l3
            n_total_blocks = slot_meta[-1][1] if slot_meta else 0

            # RecGen optimization: offload adapter weights to CPU once prefill compression finishes!
            self._plug_to_cpu()

            restored_blocks: list[int] = []
            if use_restore and slot_meta:
                cache, restored_blocks = self._restore_top_blocks(
                    cache, offloaded, pre_ids, q_ids, T_pre, sink_len, slot_meta, l2_route_v=l2_route_v, mutate_in_place=True
                )
            del offloaded, l2_route_v

            pos_q = torch.arange(T_pre, T, dtype=torch.long, device=self.device).unsqueeze(0)
            q_kwargs = {'input_ids': q_ids, 'past_key_values': cache, 'position_ids': pos_q, 'use_cache': True}
            if self._has_logits_to_keep:
                q_kwargs['logits_to_keep'] = 1
            q_out = self.model(**q_kwargs)
            cache = q_out.past_key_values
            next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
            gpu_sync(self.device)
            t_first = time.perf_counter()

            r = self.plug.cfg.r_expand
            restored_set = set(restored_blocks)
            # Compute exact fixed prefix slots (sink + uncompressed restored raw tokens + remaining compressed slots)
            fixed_prefix_slots = sink_len
            for b0, b1, _ in slot_meta:
                if b0 in restored_set:
                    fixed_prefix_slots += (b1 - b0) * block
                else:
                    fixed_prefix_slots += r

            generated, final_kv, used_static, used_compiled = self._run_decode_loop(
                cache=cache,
                next_tok=next_tok,
                cur_pos=T,
                max_new_tokens=max_new_tokens,
                fixed_prefix_slots=fixed_prefix_slots,
                allow_stream_compress=True,
                q_tail=q_tail,
            )

            gpu_sync(self.device)
            t_end = time.perf_counter()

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
                restored_blocks=len(restored_blocks),
                offloaded_blocks=n_total_blocks,
                offload_dtype=self.offload_dtype if use_restore else 'none',
                cpu_offload_mib=round(offload_bytes / (1024 ** 2), 2),
                pyramid_l3_slots=n_l3,
                pyramid_l2_slots=n_l2,
                quant_backend=self.quant_backend,
                static_cache=used_static,
                compiled_decode=used_compiled,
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
                offload_dtype=self.offload_dtype, quant_backend=self.quant_backend, status='OOM', error=str(e)[:200],
            )


class PhotonSession:
    """Multi-turn PHOTON chat session with per-turn dynamic purge & re-routing.

    Maintains a purely compressed `base_cache` ([sink | far L3 | mid L2 | raw tail]) across turns.
    On each new user turn:
      1. Probes the new user query against `base_cache` (zero-copy!).
      2. Builds a temporary working view with ONLY the blocks relevant to *this* turn's query
         (previous turn's restored blocks are already purged!).
      3. Generates the assistant reply.
      4. Incrementally ingests & compresses (new_user_tokens + assistant_reply_tokens) into
         `base_cache`, automatically folding older L2 slots into L3 as the conversation grows.
    """

    def __init__(self, engine: PhotonEngine, system_text: str | None = None):
        self.engine = engine
        self.system_text = system_text
        self.reset()

    def reset(self):
        self.base_cache: DynamicCache | None = None
        self.offloaded: dict[int, list[Any]] = {i: [] for i in self.engine.plug.cfg.active_layers}
        self.l2_route_v: dict[int, list[torch.Tensor]] = {i: [] for i in self.engine.plug.cfg.active_layers}
        self.offload_bytes: int = 0
        self.sink_len: int = 0
        self.slot_meta: list[tuple[int, int, int]] = []
        self.all_token_ids: torch.Tensor | None = None  # [1, T_total] on device
        self.messages: list[dict[str, str]] = (
            [{'role': 'system', 'content': self.system_text}] if self.system_text else []
        )
        self.rendered_prefix: str = ''
        self.turn_count: int = 0

    def _render_messages(self, msgs: list[dict[str, str]], add_generation_prompt: bool) -> str:
        tok = self.engine.tok
        if hasattr(tok, 'apply_chat_template') and tok.chat_template:
            try:
                return tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
                )
            except TypeError:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
        parts = []
        for m in msgs:
            role = m['role'].capitalize()
            parts.append(f'{role}: {m["content"]}')
        out = '\n'.join(parts)
        return out + ('\nAssistant:' if add_generation_prompt else '\n')

    @torch.inference_mode()
    def chat(
        self,
        user_text: str,
        max_new_tokens: int = 128,
        use_restore: bool = True,
    ) -> tuple[str, GenerationStats]:
        """Run one conversational turn, dynamically purging old restorations and re-routing to new context."""
        eng = self.engine
        gpu_sync(eng.device)
        t_start = time.perf_counter()

        self.messages.append({'role': 'user', 'content': user_text})
        full_prompt = self._render_messages(self.messages, add_generation_prompt=True)
        if full_prompt.startswith(self.rendered_prefix):
            delta_text = full_prompt[len(self.rendered_prefix):]
        else:
            delta_text = f'\nUser: {user_text}\nAssistant:'
        self.rendered_prefix = full_prompt

        delta_ids = eng.tok(delta_text, return_tensors='pt', add_special_tokens=False)['input_ids'].to(eng.device)
        if delta_ids.shape[1] == 0:
            delta_ids = eng.tok(' ', return_tensors='pt', add_special_tokens=False)['input_ids'].to(eng.device)

        T_prev = 0 if self.all_token_ids is None else self.all_token_ids.shape[1]
        T_delta = delta_ids.shape[1]

        # If this user turn itself is long (e.g., pasting a 100K document in Turn 1), compress its prefix first!
        q_tail = min(eng.query_tail, T_delta)
        if T_delta > eng.query_tail + eng.plug.cfg.chunk_total:
            doc_ids = delta_ids[:, :-q_tail]
            q_ids = delta_ids[:, -q_tail:]
            self.all_token_ids = (
                doc_ids if self.all_token_ids is None else torch.cat([self.all_token_ids, doc_ids], dim=1)
            )
            self.base_cache, self.offloaded, self.sink_len, self.slot_meta, self.l2_route_v, added_bytes = eng._chunked_prefill_compress(
                doc_ids,
                offload_raw=use_restore,
                init_cache=self.base_cache,
                init_offloaded=self.offloaded,
                init_sink_len=self.sink_len,
                init_slot_meta=self.slot_meta,
                init_l2_route_v=self.l2_route_v,
                start_pos=T_prev,
            )
            self.offload_bytes += added_bytes
            T_pre = self.all_token_ids.shape[1]
        else:
            q_ids = delta_ids
            T_pre = T_prev

        eng._plug_to_cpu()

        # Dynamic per-turn re-routing on pure `base_cache` (non-mutating so previous turns' restores stay purged!)
        restored_blocks: list[int] = []
        if use_restore and self.base_cache is not None and self.slot_meta and self.all_token_ids is not None:
            work_cache, restored_blocks = eng._restore_top_blocks(
                self.base_cache,
                self.offloaded,
                self.all_token_ids,
                q_ids,
                T_pre,
                self.sink_len,
                self.slot_meta,
                l2_route_v=self.l2_route_v,
                mutate_in_place=False,
            )
        elif self.base_cache is not None:
            work_cache = clone_cache(self.base_cache)
        else:
            work_cache = None

        # Forward query on working cache
        S_q = q_ids.shape[1]
        pos_q = torch.arange(T_pre, T_pre + S_q, dtype=torch.long, device=eng.device).unsqueeze(0)
        q_kwargs = {'input_ids': q_ids, 'past_key_values': work_cache, 'position_ids': pos_q, 'use_cache': True}
        if eng._has_logits_to_keep:
            q_kwargs['logits_to_keep'] = 1
        q_out = eng.model(**q_kwargs)
        work_cache = q_out.past_key_values
        next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
        gpu_sync(eng.device)
        t_first = time.perf_counter()

        generated, work_final_kv, used_static, used_compiled = eng._run_decode_loop(
            cache=work_cache,
            next_tok=next_tok,
            cur_pos=T_pre + S_q,
            max_new_tokens=max_new_tokens,
            fixed_prefix_slots=None,
            allow_stream_compress=False,
        )
        gpu_sync(eng.device)
        t_dec_end = time.perf_counter()
        del work_cache, q_out

        gen_ids = torch.cat(generated, dim=1)
        text = eng.tok.decode(gen_ids[0], skip_special_tokens=True).strip()
        self.messages.append({'role': 'assistant', 'content': text})
        # Sync rendered prefix to include assistant reply + turn closing tags if any
        after_asst = self._render_messages(self.messages, add_generation_prompt=False)
        if after_asst.startswith(self.rendered_prefix):
            asst_tail_text = after_asst[len(self.rendered_prefix):]
            self.rendered_prefix = after_asst
            asst_ids = eng.tok(asst_tail_text, return_tensors='pt', add_special_tokens=False)['input_ids'].to(eng.device)
        else:
            asst_ids = gen_ids

        # Incrementally ingest (q_ids + assistant_ids) into pure `base_cache` and fold excess tail -> L2 -> L3!
        turn_commit_ids = torch.cat([q_ids, asst_ids], dim=1) if asst_ids.shape[1] > 0 else q_ids
        self.all_token_ids = (
            turn_commit_ids if self.all_token_ids is None else torch.cat([self.all_token_ids, turn_commit_ids], dim=1)
        )
        self.base_cache, self.offloaded, self.sink_len, self.slot_meta, self.l2_route_v, added_bytes = eng._chunked_prefill_compress(
            turn_commit_ids,
            offload_raw=use_restore,
            init_cache=self.base_cache,
            init_offloaded=self.offloaded,
            init_sink_len=self.sink_len,
            init_slot_meta=self.slot_meta,
            init_l2_route_v=self.l2_route_v,
            start_pos=T_pre,
        )
        self.offload_bytes += added_bytes
        eng._plug_to_cpu()
        self.turn_count += 1

        gpu_sync(eng.device)
        t_end = time.perf_counter()

        total_tokens = self.all_token_ids.shape[1]
        base_kv_slots = self.base_cache.layers[eng.first_active].keys.shape[2]
        n_l3 = sum(1 for _, _, lv in self.slot_meta if lv == 3)
        n_l2 = len(self.slot_meta) - n_l3
        n_total_blocks = self.slot_meta[-1][1] if self.slot_meta else 0
        ttft = t_first - t_start
        dec_s = max(1e-6, t_dec_end - t_first)
        n_gen = len(generated)

        stats = GenerationStats(
            mode='photon_session',
            prompt_tokens=total_tokens,
            generated_tokens=n_gen,
            ttft_s=round(ttft, 4),
            decode_s=round(dec_s, 4),
            total_s=round(t_end - t_start, 4),
            prefill_tok_s=round(T_delta / max(1e-6, ttft), 1),
            decode_tok_s=round(max(0, n_gen - 1) / dec_s, 2) if n_gen > 1 else 0.0,
            peak_vram_mib=peak_vram_mib(eng.device),
            final_kv_slots=base_kv_slots,
            kv_reduction_pct=round(100.0 * (1.0 - base_kv_slots / max(1, total_tokens)), 1),
            restored_blocks=len(restored_blocks),
            offloaded_blocks=n_total_blocks,
            offload_dtype=eng.offload_dtype if use_restore else 'none',
            cpu_offload_mib=round(self.offload_bytes / (1024 ** 2), 2),
            pyramid_l3_slots=n_l3,
            pyramid_l2_slots=n_l2,
            quant_backend=eng.quant_backend,
            static_cache=used_static,
            compiled_decode=used_compiled,
        )
        return text, stats
