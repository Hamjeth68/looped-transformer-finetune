"""Checks for src/probe_loops.py on a tiny random Llama (no download needed)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looped import apply_plan  # noqa: E402
from probe_loops import (collect_states, loop_exit_slots, position_r2, probe, split_block_indices,  # noqa: E402
                         token_identity_acc)
from test_looped import tiny_model  # noqa: E402

PLAN3 = "0-1, (2-3)x3, 4-5"


def test_loop_exit_slots():
    assert loop_exit_slots(PLAN3, 6) == [3, 5, 7]
    assert loop_exit_slots("0-3, (4-5)x2", 6) == [5, 7]  # loop at the very end


def test_block_split_is_deterministic_disjoint_and_complete():
    fit, score = split_block_indices(9, seed=7)
    assert (fit, score) == split_block_indices(9, seed=7)
    assert set(fit).isdisjoint(score)
    assert sorted(fit + score) == list(range(9))
    assert len(fit) == 4 and len(score) == 5
    with pytest.raises(ValueError):
        split_block_indices(1, seed=0)


def test_exit_states_match_shallower_plan():
    """Causal stack: the exit of iteration 1 must not depend on how many loops follow."""
    m = tiny_model(); x = torch.randint(0, 97, (4, 10))
    orig = apply_plan(m, PLAN3)
    deep = collect_states(m, x, "cpu", 2, loop_exit_slots(PLAN3, 6))
    assert len(deep) == 4 and deep[0].shape == (40, 32)
    apply_plan(m, "0-1, (2-3)x1, 4-5", original_layers=orig)
    shallow = collect_states(m, x, "cpu", 2, loop_exit_slots("0-1, (2-3)x1, 4-5", 6))
    assert torch.allclose(deep[0], shallow[0], atol=1e-6)
    assert torch.allclose(deep[1], shallow[1], atol=1e-5)
    assert not torch.allclose(deep[1], deep[2], atol=1e-4)


def test_ridge_probes_recover_planted_signal():
    torch.manual_seed(0)
    n, d = 4000, 16
    pos = torch.randint(0, 64, (n,))
    X = torch.randn(n, d); X[:, 0] = pos.float()
    assert position_r2(X[:2000], pos[:2000], X[2000:], pos[2000:], lam=1.0) > 0.99
    noise = torch.randn(n, d)
    assert position_r2(noise[:2000], pos[:2000], noise[2000:], pos[2000:], lam=1.0) < 0.05

    E = torch.randn(50, d); ids = torch.randint(0, 50, (n,))
    Xe = E[ids] + 0.01 * torch.randn(n, d)
    assert token_identity_acc(Xe[:2000], ids[:2000], Xe[2000:], ids[2000:], E, lam=1.0) > 0.95
    assert token_identity_acc(noise[:2000], ids[:2000], noise[2000:], ids[2000:], E, lam=1.0) < 0.2


def test_probe_end_to_end_and_restores_plan():
    m = tiny_model(); x = torch.randint(0, 97, (6, 12))
    orig = apply_plan(m, "0-1, (2-3)x2, 4-5")
    with torch.no_grad():
        before = m(input_ids=x, use_cache=False).logits
    with pytest.raises(ValueError):  # re-planning without the original layers would scramble them
        probe(m, "0-1, (2-3)x2, 4-5", 4, x, "cpu", 3, lam=1.0)
    res = probe(m, "0-1, (2-3)x2, 4-5", 4, x, "cpu", 3, lam=1.0, originals=orig)
    assert [r["loop"] for r in res["probes"]] == [0, 1, 2, 3, 4]
    assert list(res["loop_sweep_loss"]) == ["1", "2", "3", "4"]
    assert sorted(res["fit_block_indices"] + res["score_block_indices"]) == list(range(6))
    with torch.no_grad():
        assert torch.allclose(before, m(input_ids=x, use_cache=False).logits, atol=1e-6)
