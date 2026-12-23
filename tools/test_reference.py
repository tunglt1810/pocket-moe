"""The layer-by-layer driver must equal one full pass of the reference model."""

import torch
from reference import run_layers
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


def small_model():
    torch.manual_seed(1)
    config = Qwen4MoeTextConfig(
        vocab_size=300,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ngram_vocab_size_base=1000,
        heads_per_ngram=8,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        eos_token_id=0,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    )
    model = Qwen4MoeForCausalLM(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    return config, model


def test_layer_by_layer_equals_full_pass():
    config, model = small_model()
    state = model.state_dict()
    tokens = torch.randint(0, 300, (40,))
    with torch.no_grad():
        full = model(input_ids=tokens[None], use_cache=False).logits[0]
    out = run_layers(config, lambda name: state[name], "model.", tokens, last=40, hidden=True)
    assert torch.allclose(out["logits"], full, atol=1e-5)
    assert out["routes"].shape == (4, 40, 2)
    assert out["hidden.4"].shape == (40, 256)
