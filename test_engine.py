"""Comprehensive unit tests for PhotonEngine (CPU, fast)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine import PhotonEngine
from photon_plug import PhotonPlug


def _make_engine():
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4)
    return PhotonEngine(model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16)


def test_short_prompt_bitwise_exact():
    engine = _make_engine()
    ids = engine.tok('Hello world, testing short prompt bypass.', return_tensors='pt')['input_ids']
    b_text, b_stats = engine.generate_baseline(ids, max_new_tokens=16)
    p_text, p_stats = engine.generate_photon(ids, max_new_tokens=16, use_restore=True)
    assert p_stats.mode == 'photon_bypass'
    assert b_text == p_text
    assert b_stats.generated_tokens == p_stats.generated_tokens


def test_chunked_prefill_and_cpu_offload():
    engine = _make_engine()
    # 160 prompt tokens -> chunk_size=32 => 5 chunks; pre_ids=144 tokens -> compresses multiple 16-tok blocks
    ids = torch.randint(100, 1000, (1, 160))
    text_r, stats_r = engine.generate_photon(ids, max_new_tokens=20, use_restore=True)
    text_c, stats_c = engine.generate_photon(ids, max_new_tokens=20, use_restore=False)
    assert stats_r.status == 'ok' and stats_c.status == 'ok'
    assert stats_r.offloaded_blocks >= 4
    assert stats_r.restored_blocks == 2
    assert stats_c.restored_blocks == 0
    assert stats_c.final_kv_slots < stats_r.final_kv_slots < 160 + 20
    assert stats_c.kv_reduction_pct > 50.0
    print('chunked restore stats:', stats_r.to_dict())
    print('chunked compress stats:', stats_c.to_dict())


if __name__ == '__main__':
    test_short_prompt_bitwise_exact()
    test_chunked_prefill_and_cpu_offload()
    print('ALL ENGINE TESTS PASSED')
