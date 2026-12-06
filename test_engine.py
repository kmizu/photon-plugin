"""Comprehensive unit tests for PhotonEngine (CPU, fast)."""
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine import PhotonEngine, export_photon_model, pack_kv_cpu, packed_nbytes, unpack_kv_gpu
from photon_plug import PhotonPlug
from single_safetensors import export_single_safetensors


def _make_engine(offload_dtype='int8'):
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4)
    return PhotonEngine(model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16, offload_dtype=offload_dtype)


def test_short_prompt_bitwise_exact():
    engine = _make_engine()
    ids = engine.tok('Hello world, testing short prompt bypass.', return_tensors='pt')['input_ids']
    b_text, b_stats = engine.generate_baseline(ids, max_new_tokens=16)
    p_text, p_stats = engine.generate_photon(ids, max_new_tokens=16, use_restore=True)
    assert p_stats.mode == 'photon_bypass'
    assert b_text == p_text
    assert b_stats.generated_tokens == p_stats.generated_tokens


def test_int8_cpu_offload_halves_ram_and_preserves_values():
    x = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
    p_bf16 = pack_kv_cpu(x, 'bf16')
    p_int8 = pack_kv_cpu(x, 'int8')
    assert packed_nbytes(p_int8) < packed_nbytes(p_bf16) * 0.6
    rec = unpack_kv_gpu(p_int8, torch.device('cpu'), torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(x.float().flatten(), rec.float().flatten(), dim=0).item()
    assert cos > 0.999, f'unexpected int8 cosine {cos}'


def test_chunked_prefill_and_cpu_offload():
    engine_i8 = _make_engine(offload_dtype='int8')
    engine_bf = _make_engine(offload_dtype='bf16')
    ids = torch.randint(100, 1000, (1, 160))
    _, stats_i8 = engine_i8.generate_photon(ids, max_new_tokens=20, use_restore=True)
    _, stats_bf = engine_bf.generate_photon(ids, max_new_tokens=20, use_restore=True)
    _, stats_c = engine_i8.generate_photon(ids, max_new_tokens=20, use_restore=False)
    assert stats_i8.status == 'ok' and stats_c.status == 'ok'
    assert stats_i8.offloaded_blocks >= 4
    assert stats_i8.restored_blocks == 2
    assert stats_i8.cpu_offload_mib < stats_bf.cpu_offload_mib * 0.6
    assert stats_c.final_kv_slots < stats_i8.final_kv_slots < 160 + 20
    print(f'CPU offload RAM: bf16={stats_bf.cpu_offload_mib} MiB -> int8={stats_i8.cpu_offload_mib} MiB')


def test_export_and_single_dir_load():
    engine = _make_engine()
    with tempfile.TemporaryDirectory() as td:
        ad_path = Path(td) / 'adapter.safetensors'
        engine.plug.save_adapter(ad_path)
        exp_dir = Path(td) / 'distilgpt2-photon'
        res = export_photon_model(
            model_id_or_dir='distilbert/distilgpt2',
            adapter_path=ad_path,
            out_dir=exp_dir,
            bundle_weights=True,
            chunk_size=32,
            restore_blocks=2,
            query_tail=16,
            offload_dtype='int8',
        )
        assert (exp_dir / 'photon_adapter.safetensors').exists()
        assert (exp_dir / 'photon_config.json').exists()
        assert (exp_dir / 'photon_manifest.json').exists()
        assert res['manifest']['bundled_weights'] is True

        # Load directly from single exported directory with zero extra args!
        loaded = PhotonEngine.from_pretrained(exp_dir, load_4bit=False, device='cpu')
        ids = torch.randint(100, 1000, (1, 128))
        text, stats = loaded.generate_photon(ids, max_new_tokens=10, use_restore=True)
        assert stats.status == 'ok' and stats.offload_dtype == 'int8'
        print('exported dir load OK:', stats.to_dict())


def test_single_safetensors_export_and_load():
    engine = _make_engine()
    with tempfile.TemporaryDirectory() as td:
        ad_path = Path(td) / 'adapter.safetensors'
        engine.plug.save_adapter(ad_path)
        single_dir = Path(td) / 'distilgpt2-single'
        res = export_single_safetensors(
            model_id_or_dir='distilbert/distilgpt2',
            adapter_path=ad_path,
            out_dir=single_dir,
            chunk_size=32,
            restore_blocks=2,
            query_tail=16,
            offload_dtype='int8',
        )
        # Verify ONLY ONE .safetensors file exists and NO separate photon_config/adapter files!
        st_files = list(single_dir.glob('*.safetensors'))
        assert len(st_files) == 1 and st_files[0].name == 'model.safetensors'
        assert not (single_dir / 'photon_adapter.safetensors').exists()
        assert not (single_dir / 'photon_config.json').exists()
        assert res['n_base_tensors'] > 0 and res['n_photon_tensors'] > 0

        loaded = PhotonEngine.from_pretrained(single_dir, load_4bit=False, device='cpu')
        ids = torch.randint(100, 1000, (1, 128))
        _, stats = loaded.generate_photon(ids, max_new_tokens=10, use_restore=True)
        assert stats.status == 'ok' and stats.offload_dtype == 'int8'
        print('SINGLE safetensors export & load OK:', res['n_base_tensors'], '+', res['n_photon_tensors'], 'tensors')


if __name__ == '__main__':
    test_short_prompt_bitwise_exact()
    test_int8_cpu_offload_halves_ram_and_preserves_values()
    test_chunked_prefill_and_cpu_offload()
    test_export_and_single_dir_load()
    test_single_safetensors_export_and_load()
    print('ALL ENGINE TESTS PASSED')
