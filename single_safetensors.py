"""Streaming single-safetensors merger for photon-plugin.

Merges all tensors from a Hugging Face model's safetensors shard(s) and a calibrated
PHOTON adapter into a SINGLE `model.safetensors` file with embedded `__metadata__`,
using constant (~8 MiB) RAM via raw-byte streaming copy.
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from photon_plug import PhotonPlug

PHOTON_PREFIX = 'photon_plug.'
CHUNK_BYTES = 8 * 1024 * 1024


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len).decode('utf-8'))
    return header, 8 + header_len


def _tensor_to_raw_bytes(t: torch.Tensor, save_dtype: str = 'bf16') -> tuple[str, list[int], bytes]:
    t = t.detach().cpu().contiguous()
    if save_dtype == 'bf16':
        t_bf = t.to(torch.bfloat16)
        return 'BF16', list(t_bf.shape), t_bf.view(torch.uint16).numpy().tobytes()
    t_fp = t.float()
    return 'F32', list(t_fp.shape), t_fp.numpy().tobytes()


def export_single_safetensors(
    model_id_or_dir: str,
    adapter_path: str | Path,
    out_dir: str | Path,
    chunk_size: int = 512,
    restore_blocks: int = 8,
    query_tail: int = 24,
    offload_dtype: str = 'int8',
) -> dict[str, Any]:
    """Convert a base HF model + PHOTON adapter into a SINGLE `model.safetensors` directory.

    The resulting `out_dir` contains:
      - `model.safetensors`: ALL base model weights + `photon_plug.*` adapter tensors + embedded PHOTON metadata
      - Base model `config.json`, tokenizer files, `generation_config.json`, `LICENSE`, etc.
      - No separate `photon_adapter.safetensors` or `model.safetensors.index.json` required!

    Load directly via `PhotonEngine.from_pretrained(out_dir)`.
    """
    adapter_path = Path(adapter_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = Path(model_id_or_dir)
    if not src_dir.exists():
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(model_id_or_dir, local_files_only=False))

    # Locate all base safetensors shards in deterministic order
    shards = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix == '.safetensors' and not p.name.startswith('photon_')
    )
    if not shards:
        raise FileNotFoundError(f'No .safetensors files found in {src_dir}')

    # Copy non-weight config / tokenizer assets (skip index.json since output is a single file)
    copied_assets: list[str] = []
    for item in src_dir.iterdir():
        if item.is_dir() or item.name.startswith('.'):
            continue
        if item.suffix == '.safetensors' or item.name == 'model.safetensors.index.json':
            continue
        if item.suffix in ('.json', '.jinja', '.model', '.txt') or item.name in ('LICENSE', 'README.md'):
            shutil.copy2(item.resolve(), out_dir / item.name)
            copied_assets.append(item.name)

    # Load PHOTON adapter on CPU
    plug = PhotonPlug.load_adapter(adapter_path, device='cpu')
    adapter_sd = plug.state_dict()

    # Build unified header and streaming copy plan
    out_header: dict[str, Any] = {}
    copy_plan: list[tuple[Path, int, int]] = []  # (src_path, abs_start, nbytes)
    merged_meta: dict[str, str] = {}
    offset = 0
    n_base_tensors = 0

    for shard in shards:
        hdr, data_base = _read_safetensors_header(shard)
        if '__metadata__' in hdr and isinstance(hdr['__metadata__'], dict):
            for mk, mv in hdr['__metadata__'].items():
                if not mk.startswith('photon_'):
                    merged_meta[mk] = str(mv)
        # Preserve original tensor order within each shard for sequential I/O
        entries = [(k, v) for k, v in hdr.items() if k != '__metadata__']
        entries.sort(key=lambda kv: kv[1]['data_offsets'][0])
        for name, info in entries:
            if name.startswith(PHOTON_PREFIX):
                continue
            s0, s1 = info['data_offsets']
            nbytes = s1 - s0
            out_header[name] = {
                'dtype': info['dtype'],
                'shape': info['shape'],
                'data_offsets': [offset, offset + nbytes],
            }
            copy_plan.append((shard, data_base + s0, nbytes))
            offset += nbytes
            n_base_tensors += 1

    # Append PHOTON adapter tensors with `photon_plug.` prefix
    adapter_blobs: list[bytes] = []
    for k, tensor in adapter_sd.items():
        dtype_str, shape, raw = _tensor_to_raw_bytes(tensor)
        nbytes = len(raw)
        out_header[f'{PHOTON_PREFIX}{k}'] = {
            'dtype': dtype_str,
            'shape': shape,
            'data_offsets': [offset, offset + nbytes],
        }
        adapter_blobs.append(raw)
        offset += nbytes

    # Embed PHOTON metadata directly in `__metadata__`
    merged_meta['photon_format'] = 'single-safetensors-v1'
    merged_meta['photon_prefix'] = PHOTON_PREFIX
    merged_meta['photon_adapter_config'] = json.dumps({
        'n_layers': plug.cfg.n_layers,
        'n_kv_heads': plug.cfg.n_kv_heads,
        'head_dim': plug.cfg.head_dim,
        'chunk_sizes': list(plug.cfg.chunk_sizes),
        'r_expand': plug.cfg.r_expand,
        'local_window': plug.cfg.local_window,
        'keep_sink': plug.cfg.keep_sink,
        'target_layers': None if plug.cfg.target_layers is None else list(plug.cfg.target_layers),
        'rank': plug.cfg.rank,
    })
    merged_meta['photon_runtime_defaults'] = json.dumps({
        'chunk_size': chunk_size,
        'restore_blocks': restore_blocks,
        'query_tail': query_tail,
        'offload_dtype': offload_dtype,
    })
    out_header['__metadata__'] = merged_meta

    header_bytes = json.dumps(out_header, separators=(',', ':')).encode('utf-8')
    # Pad header to 8-byte alignment
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b' ' * pad

    out_st = out_dir / 'model.safetensors'
    with open(out_st, 'wb') as out_f:
        out_f.write(struct.pack('<Q', len(header_bytes)))
        out_f.write(header_bytes)

        # Stream base shards in contiguous runs for max disk speed
        cur_shard: Path | None = None
        src_f = None
        try:
            for shard, abs_start, nbytes in copy_plan:
                if shard != cur_shard:
                    if src_f is not None:
                        src_f.close()
                    src_f = open(shard, 'rb')
                    cur_shard = shard
                src_f.seek(abs_start)
                rem = nbytes
                while rem > 0:
                    buf = src_f.read(min(CHUNK_BYTES, rem))
                    if not buf:
                        raise EOFError(f'Unexpected EOF reading {shard}')
                    out_f.write(buf)
                    rem -= len(buf)
        finally:
            if src_f is not None:
                src_f.close()

        for blob in adapter_blobs:
            out_f.write(blob)

    return {
        'out_dir': str(out_dir),
        'single_safetensors': str(out_st),
        'total_bytes': out_st.stat().st_size,
        'n_base_tensors': n_base_tensors,
        'n_photon_tensors': len(adapter_sd),
        'copied_assets': sorted(copied_assets),
    }
