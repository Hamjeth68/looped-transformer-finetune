"""v3 design helpers: plan strings for an arbitrary drop block, and the preregistered block rule.

No torch import, so these are testable anywhere.

A v3 *candidate* is a contiguous block of ``k`` layers starting at ``s`` that is removed. Its
looped partner loops the ``k`` layers immediately before it twice, exactly as in v1/v2, where
the drop block 18-23 was paired with the loop block 12-17 (s = 18, k = 6).
"""
from __future__ import annotations


def _span(lo: int, hi: int) -> str:
    return f"{lo}-{hi}" if hi > lo else f"{lo}"


def candidate_starts(k: int, n_layers: int) -> list[int]:
    """Starts s with a full loop block before the drop block and the drop block inside the model."""
    return list(range(k, n_layers - k + 1))


def drop_plan(s: int, k: int, n_layers: int) -> str:
    """Remove layers s..s+k-1, keep everything else once."""
    if not (0 <= s and s + k <= n_layers and k >= 1):
        raise ValueError(f"bad drop block s={s} k={k} for {n_layers} layers")
    parts = []
    if s > 0:
        parts.append(_span(0, s - 1))
    if s + k < n_layers:
        parts.append(_span(s + k, n_layers - 1))
    if not parts:
        raise ValueError("drop block removes every layer")
    return ", ".join(parts)


def loop_plan(s: int, k: int, n_layers: int, reps: int = 2) -> str:
    """Remove layers s..s+k-1 and loop the k layers before them ``reps`` times."""
    if s not in candidate_starts(k, n_layers):
        raise ValueError(f"no full loop block before s={s} (k={k}, {n_layers} layers)")
    parts = []
    if s - k > 0:
        parts.append(_span(0, s - k - 1))
    parts.append(f"({s - k}-{s - 1})x{reps}")
    if s + k < n_layers:
        parts.append(_span(s + k, n_layers - 1))
    return ", ".join(parts)


def select_drop_block(candidates: list[dict]) -> dict:
    """Preregistered rule: the candidate whose removal (no training) gives the lowest validation
    loss; ties broken by the lower mean angular distance across the block, then by lower start.

    Each candidate needs keys ``start``, ``drop_val_loss`` and ``angular_distance``."""
    if not candidates:
        raise ValueError("no candidates")
    return min(candidates, key=lambda c: (round(c["drop_val_loss"], 6), c["angular_distance"], c["start"]))


def select_lr(results: dict[float, float]) -> float:
    """Preregistered LR rule: lowest full-validation loss; ties go to the smaller LR."""
    if not results:
        raise ValueError("no LR results")
    return min(results, key=lambda lr: (round(results[lr], 6), lr))
