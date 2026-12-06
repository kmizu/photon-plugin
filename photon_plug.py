"""PHOTON-Plug: Frozen-weight hierarchical KV-cache compression & restoration adapter.

Inspired by PHOTON (arXiv:2512.20687v2):
- Level-1 Chunker (C1=4): compresses 4 raw KV slots -> 1 intermediate latent slot
- Level-2 Chunker (C2=4): compresses 4 Level-1 slots -> 1 coarse global slot (16x total)
- Context Converter (U): expands each coarse slot into R effective conditioning KV slots
- Local Raw Window (W): keeps the most recent W tokens uncompressed
- Streaming RecGen-style update: overflows from the raw window in blocks of C1*C2=16
  are compressed into the global cache and discarded from raw storage.

All base model weights stay 100% frozen; only this lightweight FP32 adapter is trained
and saved separately as safetensors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DynamicCache


def make_like_cache(src: DynamicCache) -> DynamicCache:
    """Create a fresh DynamicCache preserving per-layer types (e.g. DynamicSlidingWindowLayer)."""
    import copy
    dst = DynamicCache()
    dst.layers = []
    for lay in src.layers:
        new_lay = copy.copy(lay)
        new_lay.keys = None
        new_lay.values = None
        new_lay.is_initialized = False
        dst.layers.append(new_lay)
    return dst


def set_layer_kv(cache: DynamicCache, idx: int, k: torch.Tensor, v: torch.Tensor, src_layer=None):
    """Assign (k, v) to cache.layers[idx] while keeping sliding-window metadata intact."""
    lay = cache.layers[idx]
    lay.keys = k
    lay.values = v
    lay.is_initialized = True
    lay.dtype = k.dtype
    lay.device = k.device
    if src_layer is not None and hasattr(src_layer, 'cumulative_length'):
        lay.cumulative_length = src_layer.cumulative_length
    elif hasattr(lay, 'cumulative_length'):
        lay.cumulative_length = k.shape[2]


@dataclass
class PhotonPlugConfig:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    c1: int = 4
    c2: int = 4
    r_expand: int = 1
    local_window: int = 64
    keep_sink: int = 4
    target_layers: tuple[int, ...] | None = None  # None = all layers

    @property
    def chunk_total(self) -> int:
        return self.c1 * self.c2

    @property
    def compression_ratio(self) -> float:
        return (self.c1 * self.c2) / self.r_expand

    @property
    def active_layers(self) -> tuple[int, ...]:
        if self.target_layers is None:
            return tuple(range(self.n_layers))
        return tuple(self.target_layers)


class HierarchicalStreamCompressor(nn.Module):
    """Compresses a single KV tensor stream [B, H, T, D] by factor (C1*C2)/R.

    Initialized to exact uniform mean pooling (zero-init residual projections)
    so step-0 behavior is already stable and non-destructive.
    """

    def __init__(self, head_dim: int, c1: int = 4, c2: int = 4, r_expand: int = 1):
        super().__init__()
        self.head_dim = head_dim
        self.c1 = c1
        self.c2 = c2
        self.r_expand = r_expand

        # Level-1: C1 -> 1
        self.score1 = nn.Linear(head_dim, 1)
        self.proj1 = nn.Linear(c1 * head_dim, head_dim)

        # Level-2: C2 -> 1
        self.score2 = nn.Linear(head_dim, 1)
        self.proj2 = nn.Linear(c2 * head_dim, head_dim)

        # Context Converter: 1 -> R
        self.conv_norm = nn.LayerNorm(head_dim)
        self.conv_proj = nn.Linear(head_dim, r_expand * head_dim)
        self.out_scale = nn.Parameter(torch.ones(1, 1, 1, head_dim))

        self._init_identity_like()

    def _init_identity_like(self):
        # Start as pure mean pooling across each chunk
        nn.init.zeros_(self.score1.weight)
        nn.init.zeros_(self.score1.bias)
        nn.init.zeros_(self.proj1.weight)
        nn.init.zeros_(self.proj1.bias)

        nn.init.zeros_(self.score2.weight)
        nn.init.zeros_(self.score2.bias)
        nn.init.zeros_(self.proj2.weight)
        nn.init.zeros_(self.proj2.bias)

        nn.init.zeros_(self.conv_proj.weight)
        nn.init.zeros_(self.conv_proj.bias)

    def _chunk_step(
        self,
        x: torch.Tensor,
        chunk_size: int,
        scorer: nn.Linear,
        proj: nn.Linear,
    ) -> torch.Tensor:
        # x: [B, H, T, D], T divisible by chunk_size
        B, H, T, D = x.shape
        M = T // chunk_size
        chunks = x.view(B, H, M, chunk_size, D)
        weights = F.softmax(scorer(chunks), dim=-2)  # [B, H, M, C, 1]
        pooled = (chunks * weights).sum(dim=-2)  # [B, H, M, D]
        delta = proj(chunks.reshape(B, H, M, chunk_size * D))
        return pooled + delta

    def encode_hierarchy(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (level1 [B, H, T/C1, D], level2 [B, H, T/(C1*C2), D])."""
        x = x.float()
        x1 = self._chunk_step(x, self.c1, self.score1, self.proj1)
        x2 = self._chunk_step(x1, self.c2, self.score2, self.proj2)
        return x1, x2

    def convert(self, x2: torch.Tensor) -> torch.Tensor:
        """Expand level-2 coarse latents [B, H, M2, D] -> [B, H, M2*R, D]."""
        B, H, M2, D = x2.shape
        delta = self.conv_proj(self.conv_norm(x2)).view(B, H, M2, self.r_expand, D)
        base = x2.unsqueeze(-2).expand(B, H, M2, self.r_expand, D)
        out = (base + delta).reshape(B, H, M2 * self.r_expand, D)
        return out * self.out_scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress [B, H, T, D] -> ([B, H, T/(C1*C2)*R, D], rec_loss)."""
        orig_dtype = x.dtype
        _, x2 = self.encode_hierarchy(x)
        out = self.convert(x2)

        # Recursive consistency proxy: compare mean of each original C1*C2 block
        # against the mean of its R converted slots (cosine distance).
        B, H, T, D = x.shape
        block = self.c1 * self.c2
        M2 = T // block
        orig_mean = x.float().view(B, H, M2, block, D).mean(dim=-2)
        rec_mean = out.view(B, H, M2, self.r_expand, D).mean(dim=-2)
        rec_loss = (1.0 - F.cosine_similarity(rec_mean, orig_mean, dim=-1)).mean()

        return out.to(orig_dtype), rec_loss


class LayerPhotonAdapter(nn.Module):
    """Per-layer K and V hierarchical compressor + converter."""

    def __init__(self, cfg: PhotonPlugConfig):
        super().__init__()
        self.k_comp = HierarchicalStreamCompressor(cfg.head_dim, cfg.c1, cfg.c2, cfg.r_expand)
        self.v_comp = HierarchicalStreamCompressor(cfg.head_dim, cfg.c1, cfg.c2, cfg.r_expand)

    def forward(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_c, k_rec = self.k_comp(k)
        v_c, v_rec = self.v_comp(v)
        return k_c, v_c, 0.5 * (k_rec + v_rec)


class PhotonPlug(nn.Module):
    """Full-model external FP32 PHOTON KV compression adapter."""

    def __init__(self, cfg: PhotonPlugConfig):
        super().__init__()
        self.cfg = cfg
        self.active_set = set(cfg.active_layers)
        self.adapters = nn.ModuleDict({
            str(i): LayerPhotonAdapter(cfg) for i in cfg.active_layers
        })

    @classmethod
    def from_model_config(
        cls,
        model_config,
        c1: int = 4,
        c2: int = 4,
        r_expand: int = 1,
        local_window: int = 64,
        keep_sink: int = 4,
    ) -> 'PhotonPlug':
        # Support multimodal wrapper configs (e.g. Gemma4Unified)
        tcfg = getattr(model_config, 'text_config', model_config)
        n_layers = getattr(tcfg, 'num_hidden_layers', None) or getattr(tcfg, 'n_layer')
        n_heads = getattr(tcfg, 'num_attention_heads', None) or getattr(tcfg, 'n_head')
        layer_types = getattr(tcfg, 'layer_types', None)
        per_layer = getattr(tcfg, 'per_layer_config', None)
        if layer_types is not None and any(t == 'full_attention' for t in layer_types):
            target_layers = tuple(i for i, t in enumerate(layer_types) if t == 'full_attention')
            if per_layer is not None:
                lcfg = per_layer[target_layers[0]]
                n_kv_heads = getattr(lcfg, 'num_key_value_heads', n_heads)
                head_dim = getattr(lcfg, 'head_dim', None) or (getattr(tcfg, 'hidden_size') // n_heads)
            else:
                n_kv_heads = getattr(tcfg, 'num_global_key_value_heads', None) or getattr(tcfg, 'num_key_value_heads', None) or n_heads
                head_dim = getattr(tcfg, 'global_head_dim', None) or getattr(tcfg, 'head_dim', None) or ((getattr(tcfg, 'hidden_size', None) or getattr(tcfg, 'n_embd')) // n_heads)
        else:
            target_layers = None
            n_kv_heads = getattr(tcfg, 'num_key_value_heads', None) or n_heads
            hidden = getattr(tcfg, 'hidden_size', None) or getattr(tcfg, 'n_embd')
            head_dim = getattr(tcfg, 'head_dim', None) or (hidden // n_heads)
        cfg = PhotonPlugConfig(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            c1=c1,
            c2=c2,
            r_expand=r_expand,
            local_window=local_window,
            keep_sink=keep_sink,
            target_layers=target_layers,
        )
        return cls(cfg)

    def compress_cache(
        self,
        past_key_values: DynamicCache,
        keep_tail: int | None = None,
        keep_sink: int | None = None,
    ) -> tuple[DynamicCache, torch.Tensor, dict]:
        """Compress the middle of a DynamicCache: [raw sink | 1/16 compressed middle | raw tail].

        Non-target layers (e.g. sliding_attention in Gemma 4) are passed through untouched.
        """
        if keep_tail is None:
            keep_tail = self.cfg.local_window
        if keep_sink is None:
            keep_sink = self.cfg.keep_sink
        block = self.cfg.chunk_total

        new_cache = make_like_cache(past_key_values)
        rec_losses = []
        orig_len = 0
        sink_len = 0
        comp_slots = 0
        raw_tail_len = 0

        for i in range(self.cfg.n_layers):
            src_lay = past_key_values.layers[i]
            k = src_lay.keys
            v = src_lay.values
            if i not in self.active_set:
                set_layer_kv(new_cache, i, k.clone(), v.clone(), src_layer=src_lay)
                continue

            adapter = self.adapters[str(i)]
            T = k.shape[2]
            orig_len = T
            actual_sink = min(keep_sink, T)
            compressible = max(0, T - actual_sink - keep_tail)
            n_blocks = compressible // block
            cut_end = actual_sink + n_blocks * block

            if n_blocks > 0:
                k_mid = k[:, :, actual_sink:cut_end, :]
                v_mid = v[:, :, actual_sink:cut_end, :]
                k_c, v_c, r_loss = adapter(k_mid, v_mid)
                rec_losses.append(r_loss)

                k_parts = []
                v_parts = []
                if actual_sink > 0:
                    k_parts.append(k[:, :, :actual_sink, :])
                    v_parts.append(v[:, :, :actual_sink, :])
                k_parts.append(k_c)
                v_parts.append(v_c)
                if cut_end < T:
                    k_parts.append(k[:, :, cut_end:, :])
                    v_parts.append(v[:, :, cut_end:, :])
                k_out = torch.cat(k_parts, dim=2)
                v_out = torch.cat(v_parts, dim=2)
                sink_len = actual_sink
                comp_slots = k_c.shape[2]
                raw_tail_len = T - cut_end
            else:
                k_out, v_out = k.clone(), v.clone()
                sink_len = 0
                comp_slots = 0
                raw_tail_len = T

            set_layer_kv(new_cache, i, k_out, v_out)

        mean_rec = (
            torch.stack(rec_losses).mean()
            if rec_losses
            else torch.tensor(0.0, device=past_key_values.layers[0].keys.device)
        )
        stats = {
            'orig_tokens': orig_len,
            'sink_tokens': sink_len,
            'compressed_prefix_tokens': max(0, orig_len - sink_len - raw_tail_len),
            'compressed_slots': comp_slots,
            'raw_tail_tokens': raw_tail_len,
            'total_kv_slots': sink_len + comp_slots + raw_tail_len,
            'active_layers': len(self.active_set),
        }
        return new_cache, mean_rec, stats

    def save_adapter(self, path: str | Path):
        path = Path(path)
        meta = {
            'n_layers': str(self.cfg.n_layers),
            'n_kv_heads': str(self.cfg.n_kv_heads),
            'head_dim': str(self.cfg.head_dim),
            'c1': str(self.cfg.c1),
            'c2': str(self.cfg.c2),
            'r_expand': str(self.cfg.r_expand),
            'local_window': str(self.cfg.local_window),
            'keep_sink': str(self.cfg.keep_sink),
            'target_layers': '' if self.cfg.target_layers is None else ','.join(map(str, self.cfg.target_layers)),
        }
        save_file({k: v.detach().cpu().float() for k, v in self.state_dict().items()}, str(path), metadata=meta)

    @classmethod
    def load_adapter(cls, path: str | Path, device: str = 'cpu') -> 'PhotonPlug':
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device=device) as f:
            meta = f.metadata()
            tl_str = meta.get('target_layers', '')
            target_layers = tuple(int(x) for x in tl_str.split(',') if x) if tl_str else None
            cfg = PhotonPlugConfig(
                n_layers=int(meta['n_layers']),
                n_kv_heads=int(meta['n_kv_heads']),
                head_dim=int(meta['head_dim']),
                c1=int(meta['c1']),
                c2=int(meta['c2']),
                r_expand=int(meta['r_expand']),
                local_window=int(meta['local_window']),
                keep_sink=int(meta.get('keep_sink', '0')),
                target_layers=target_layers,
            )
            mod = cls(cfg).to(device)
            sd = {k: f.get_tensor(k) for k in f.keys()}
            mod.load_state_dict(sd)
        return mod


@torch.no_grad()
def streaming_generate_photon(
    model,
    plug: PhotonPlug,
    input_ids: torch.Tensor,
    max_new_tokens: int = 32,
) -> tuple[torch.Tensor, dict]:
    """Greedy generation using PHOTON-Plug streaming KV compression with sink preservation."""
    device = input_ids.device
    B, T_prompt = input_ids.shape
    out = model(input_ids=input_ids, use_cache=True)
    cache, _, stats = plug.compress_cache(
        out.past_key_values, keep_tail=plug.cfg.local_window, keep_sink=plug.cfg.keep_sink
    )

    next_token = out.logits[:, -1:, :].argmax(dim=-1)
    generated = [next_token]
    true_pos = T_prompt
    first_active = plug.cfg.active_layers[0]
    sink_len = stats['sink_tokens']
    n_compressed_slots = stats['compressed_slots']
    block = plug.cfg.chunk_total
    window = plug.cfg.local_window

    for _ in range(max_new_tokens - 1):
        pos_ids = torch.full((B, 1), true_pos, dtype=torch.long, device=device)
        cur_kv_len = cache.layers[first_active].keys.shape[2]
        attn_mask = torch.ones((B, cur_kv_len + 1), dtype=torch.long, device=device)
        step_out = model(
            input_ids=next_token,
            past_key_values=cache,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            use_cache=True,
        )
        cache = step_out.past_key_values
        next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_token)
        true_pos += 1

        # RecGen-style streaming flush when raw tail overflows by `block` tokens
        prefix_slots = sink_len + n_compressed_slots
        raw_len = cache.layers[first_active].keys.shape[2] - prefix_slots
        if raw_len >= window + block:
            updated = DynamicCache()
            for i in range(plug.cfg.n_layers):
                k = cache.layers[i].keys
                v = cache.layers[i].values
                if i not in plug.active_set:
                    updated.update(k, v, i)
                    continue
                adapter = plug.adapters[str(i)]
                k_pre = k[:, :, :prefix_slots, :]
                v_pre = v[:, :, :prefix_slots, :]
                k_chunk = k[:, :, prefix_slots:prefix_slots + block, :]
                v_chunk = v[:, :, prefix_slots:prefix_slots + block, :]
                k_tail = k[:, :, prefix_slots + block:, :]
                v_tail = v[:, :, prefix_slots + block:, :]
                k_new, v_new, _ = adapter(k_chunk, v_chunk)
                updated.update(
                    torch.cat([k_pre, k_new, k_tail], dim=2),
                    torch.cat([v_pre, v_new, v_tail], dim=2),
                    i,
                )
            cache = updated
            n_compressed_slots += plug.cfg.r_expand

    final_kv = cache.layers[first_active].keys.shape[2]
    final_stats = {
        'prompt_tokens': T_prompt,
        'generated_tokens': len(generated),
        'total_true_tokens': true_pos,
        'final_kv_slots': final_kv,
        'sink_tokens': sink_len,
        'compressed_slots': n_compressed_slots,
        'raw_tail_slots': final_kv - sink_len - n_compressed_slots,
    }
    return torch.cat([input_ids] + generated, dim=1), final_stats
