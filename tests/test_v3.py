"""v3 checks. The first group needs only numpy/pyyaml; the torch group runs a tiny random Llama.

Run: .venv/bin/python -m pytest -q tests
"""
import sys
from pathlib import Path

import importlib.util

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v3_plans import candidate_starts, drop_plan, loop_plan, select_drop_block, select_lr  # noqa: E402


# --- pure -----------------------------------------------------------------------------------------

def test_plans_reproduce_v1_arms():
    assert loop_plan(18, 6, 30) == "0-11, (12-17)x2, 24-29"          # == configs/compress_loop2.yaml
    assert drop_plan(18, 6, 30) == "0-17, 24-29"                     # same slots as "0-11, 12-17, 24-29"


def test_plans_at_the_edges():
    assert candidate_starts(6, 30) == list(range(6, 25))
    assert loop_plan(6, 6, 30) == "(0-5)x2, 12-29"
    assert loop_plan(24, 6, 30) == "0-17, (18-23)x2"
    assert drop_plan(24, 6, 30) == "0-23"
    assert drop_plan(0, 1, 3) == "1-2" and drop_plan(1, 1, 3) == "0, 2"
    with pytest.raises(ValueError):
        loop_plan(5, 6, 30)
    with pytest.raises(ValueError):
        drop_plan(0, 3, 3)


def test_plans_parse_to_expected_layers():
    pytest.importorskip("torch")
    from looped import parse_plan
    s = [x.layer for x in parse_plan(drop_plan(18, 6, 30), 30)]
    assert s == list(range(0, 18)) + list(range(24, 30))
    s = [x.layer for x in parse_plan(loop_plan(10, 6, 30), 30)]
    assert s == list(range(0, 4)) + list(range(4, 10)) * 2 + list(range(16, 30))


def test_selection_rules():
    c = [{"start": 8, "drop_val_loss": 3.2, "angular_distance": 0.3},
         {"start": 20, "drop_val_loss": 3.1, "angular_distance": 0.4},
         {"start": 22, "drop_val_loss": 3.1, "angular_distance": 0.2}]
    assert select_drop_block(c)["start"] == 22                       # tie on loss -> lower distance
    assert select_lr({2e-5: 3.5, 5e-5: 3.4, 1e-4: 3.4, 2e-4: 3.6}) == 5e-5  # tie -> smaller LR


def test_hellaswag_preprocess_and_scoring():
    from downstream import build_items, hellaswag_preprocess, score_item
    assert hellaswag_preprocess(" A man [title] runs [step] fast ") == "A man. runs fast"
    row = {"activity_label": "Cooking", "ctx_a": "She cuts onions.", "ctx_b": "then she",
           "endings": ["fries them.", "sleeps."], "label": "0"}
    it = build_items("hellaswag", [row])[0]
    assert it["context"] == "Cooking: She cuts onions. Then she" and it["gold"] == 0
    assert it["choices"] == [" fries them.", " sleeps."]
    # raw sum prefers the short wrong answer; per-character normalisation flips it
    r = score_item([-12.0, -10.0], [" " + "x" * 30, " y"], gold=0)
    assert r["acc"] == 0 and r["acc_norm"] == 1


def test_build_items_other_tasks():
    from downstream import build_items
    arc = {"question": "Q?", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "B"}
    assert build_items("arc_easy", [arc])[0] == {"context": "Question: Q?\nAnswer:",
                                                 "choices": [" a", " b"], "gold": 1}
    lam = build_items("lambada", [{"text": "the cat sat on the mat \n"}])[0]
    assert lam == {"context": "the cat sat on the", "choices": [" mat"], "gold": 0}
    pq = build_items("piqa", [{"goal": "g", "sol1": "x", "sol2": "y", "label": 1}])[0]
    assert pq["gold"] == 1 and pq["choices"] == [" x", " y"]


def test_paired_bootstrap_on_binary_items():
    from paired import decide, paired_bootstrap
    rng = np.random.default_rng(1)
    a = (rng.random((3, 2000)) < 0.40).astype(float)                # error rate 40%
    b = np.where(rng.random((3, 2000)) < 0.9, a, 1 - a)              # 10% discordant
    boot = paired_bootstrap(a - b, group=1, n_boot=2000)
    assert abs(boot.mean() - (a - b).mean()) < 0.005
    assert decide(boot, 0.05, 1)[0] in {"equivalent", "A better", "B better"}


def test_make_v3_arms_and_skip_reference_when_identical():
    from make_v3_configs import arms
    imp = {"k": 6, "chosen": {"start": 24}, "reference": {"start": 18}}
    a = arms(imp)
    assert a["v3_loop_best"]["plan"] == "0-17, (18-23)x2"
    assert a["v3_drop_best_x125"]["steps"] == 3750 and a["v3_drop_best_x125"]["lr_from"] == "v3_drop_best"
    assert a["v3_loop_ref"]["plan"] == "0-11, (12-17)x2, 24-29"
    assert "v3_drop_ref" not in arms({"k": 6, "chosen": {"start": 18}, "reference": {"start": 18}})


# --- torch ----------------------------------------------------------------------------------------

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
if importlib.util.find_spec("torch") is not None:
    import torch


def tiny_model(n_layers=6):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


@needs_torch
def test_boundary_states_match_hf_hidden_states():
    from layer_importance import angular_distance_matrix, boundary_states
    m = tiny_model(); x = torch.randint(0, 97, (2, 10))
    hs = boundary_states(m, x)
    ref = m(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states
    assert len(hs) == 7
    for i in range(6):                                               # HF's last state is post-norm
        assert torch.allclose(hs[i], ref[i], atol=1e-6)
    d = angular_distance_matrix(m, torch.randint(0, 97, (5, 10)), torch.device("cpu"), bs=2)
    assert d.shape == (7, 7) and torch.allclose(d, d.T, atol=1e-6)
    assert d.diagonal().abs().max() < 1e-2 and (d >= 0).all() and (d <= 1).all()


class _CharTok:
    """Minimal tokenizer stub: one token per character (ids 1..96), no special tokens."""
    bos_token_id, eos_token_id, pad_token_id = 0, 0, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(ch) % 96) for ch in text]}


@needs_torch
def test_continuation_scores_padding_invariant_and_correct():
    from downstream import continuation_scores
    m = tiny_model(); tok = _CharTok()
    pairs = [("ab", "c"), ("hello there", " wor"), ("x", "yz")]
    batched = continuation_scores(m, tok, pairs, torch.device("cpu"), bs=3)
    single = [continuation_scores(m, tok, [p], torch.device("cpu"), bs=1)[0] for p in pairs]
    for (lb, _), (ls, _) in zip(batched, single):                    # right padding must not matter
        assert abs(lb - ls) < 1e-4
    ids = torch.tensor([tok("ab")["input_ids"] + tok("c")["input_ids"]])
    with torch.no_grad():
        lp = torch.log_softmax(m(input_ids=ids).logits, -1)[0, 1, ids[0, 2]].item()
    assert abs(batched[0][0] - lp) < 1e-5


@needs_torch
def test_continuation_scores_on_looped_model():
    from downstream import continuation_scores
    from looped import apply_plan
    m = tiny_model(); apply_plan(m, "0-1, (2-3)x2, 5")
    pairs = [("abc", "d"), ("a much longer context", " e")]
    b = continuation_scores(m, _CharTok(), pairs, torch.device("cpu"), bs=2)
    s = [continuation_scores(m, _CharTok(), [p], torch.device("cpu"), bs=1)[0] for p in pairs]
    assert all(abs(x[0] - y[0]) < 1e-4 for x, y in zip(b, s))
