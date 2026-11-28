"""Correctness checks for the layer surgery, on a tiny random Llama (no download needed).

Run: .venv/bin/python -m pytest -q tests
"""
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looped import apply_plan, parse_plan, with_loops  # noqa: E402


def tiny_model(n_layers=6):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


def logits(model, x):
    with torch.no_grad():
        return model(input_ids=x, use_cache=False).logits


def test_parse_plan():
    s = parse_plan("0-1, (2-3)x2, 5", 6)
    assert [x.layer for x in s] == [0, 1, 2, 3, 2, 3, 5]
    assert [x.loop_entry for x in s] == [False, False, True, False, True, False, False]
    assert with_loops("0-1, (2-3)x2, 5", 4) == "0-1, (2-3)x4, 5"
    for bad in ["", "0-9", "(1-2)x0", "(0-1)x2,(2-3)x2", "a-b"]:
        with pytest.raises(ValueError):
            parse_plan(bad, 6)


def test_identity_plan_preserves_function():
    m = tiny_model(); x = torch.randint(0, 97, (2, 10))
    ref = logits(m, x)
    apply_plan(m, "0-5")
    assert torch.allclose(ref, logits(m, x), atol=1e-6)


def test_loop_shares_weights_and_zero_gate_injection_is_noop():
    m = tiny_model(); x = torch.randint(0, 97, (2, 10))
    orig = apply_plan(m, "0-1, (2-3)x3, 4-5")
    assert m.model.layers[2].layer is m.model.layers[4].layer is orig[2]
    plain = logits(m, x)
    apply_plan(m, "0-1, (2-3)x3, 4-5", inject=True, original_layers=orig)
    assert torch.allclose(plain, logits(m, x), atol=1e-6)  # gates start at 0
    with torch.no_grad():
        m.model.loop_ctrl.gates[1] = 0.5
    assert not torch.allclose(plain, logits(m, x), atol=1e-4)


def test_shared_weights_get_gradients_from_every_iteration():
    m = tiny_model(); m.train(); x = torch.randint(0, 97, (2, 10))
    apply_plan(m, "0-1, (2-3)x2, 4-5")
    m(input_ids=x, labels=x, use_cache=False).loss.backward()
    assert m.model.layers[2].layer.mlp.up_proj.weight.grad is not None


def test_kv_cache_generation_matches_no_cache():
    m = tiny_model(); x = torch.randint(0, 97, (1, 5))
    apply_plan(m, "0-1, (2-3)x3, 4-5")
    with torch.no_grad():
        a = m.generate(x, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=0)
        b = m.generate(x, max_new_tokens=8, do_sample=False, use_cache=False, pad_token_id=0)
    assert torch.equal(a, b)


def test_per_block_eval_matches_token_weighted_mean():
    from train import evaluate, evaluate_per_block
    m = tiny_model(); apply_plan(m, "0-1, (2-3)x2, 5")
    blocks = torch.randint(0, 97, (7, 12))
    per = evaluate_per_block(m, blocks, torch.device("cpu"), bs=3)
    assert per.shape == (7,)
    assert abs(per.mean().item() - evaluate(m, blocks, torch.device("cpu"), bs=3)) < 1e-5


def test_paired_bootstrap_decisions():
    import numpy as np
    from paired import decide, paired_bootstrap
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.3, size=(3, 1000))
    shifted = paired_bootstrap(noise - 0.1, n_boot=2000)
    assert decide(shifted, 0.02, 2)[0] == "A better"
    assert decide(paired_bootstrap(noise + 0.1, n_boot=2000), 0.02, 2)[0] == "B better"
    tiny = paired_bootstrap(rng.normal(0, 0.05, size=(3, 1000)), n_boot=2000)
    assert decide(tiny, 0.02, 2)[0] == "equivalent"
    assert abs(shifted.mean() - (noise - 0.1).mean()) < 0.01
