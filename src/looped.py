"""Layer surgery that turns a pretrained HF decoder-only model into a *looped* transformer.

A layer plan is a string such as::

    "0-11, (12-17)x3, 24-29"

meaning: run original layers 0..11 once (prelude), then the block 12..17 three times with
shared weights (the loop), then layers 24..29 (coda). Layers 18..23 are dropped. The plain
"0-29" plan reproduces the original model exactly.

Each position in the unrolled stack is a ``LayerSlot`` that wraps a (possibly shared) decoder
layer. The slot sets the attention ``layer_idx`` before each call so the KV cache gets one
entry per *slot*, which keeps ``generate()`` correct even when weights are reused.
Optional input injection adds ``gate_k * h_entry`` at the start of loop iteration k >= 1, with
gates initialised to 0 so the surgery is function-preserving at initialisation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class SlotSpec:
    layer: int          # index of the original pretrained layer whose weights are used
    loop_iter: int      # -1 outside the loop, otherwise the iteration number (0-based)
    loop_entry: bool    # True for the first layer of each loop iteration


def parse_plan(plan: str, n_layers: int) -> list[SlotSpec]:
    """Parse a layer plan string into an ordered list of slots. Raises ValueError on bad input."""
    slots: list[SlotSpec] = []
    loop_groups = 0
    for raw in [p.strip() for p in plan.split(",") if p.strip()]:
        m = re.fullmatch(r"\((\d+)-(\d+)\)x(\d+)", raw)
        if m:
            lo, hi, reps = int(m[1]), int(m[2]), int(m[3])
            loop_groups += 1
            if loop_groups > 1:
                raise ValueError("only one looped group is supported")
            if reps < 1:
                raise ValueError("loop count must be >= 1")
            for k in range(reps):
                for j, idx in enumerate(range(lo, hi + 1)):
                    slots.append(SlotSpec(idx, k, j == 0))
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", raw)
        if not m:
            raise ValueError(f"bad plan token: {raw!r}")
        lo = int(m[1]); hi = int(m[2]) if m[2] else lo
        for idx in range(lo, hi + 1):
            slots.append(SlotSpec(idx, -1, False))
    for s in slots:
        if not 0 <= s.layer < n_layers:
            raise ValueError(f"layer {s.layer} out of range 0..{n_layers - 1}")
    if not slots:
        raise ValueError("empty plan")
    return slots


def with_loops(plan: str, reps: int) -> str:
    """Return the same plan with the loop count replaced (used for test-time depth sweeps)."""
    return re.sub(r"\)x\d+", f")x{reps}", plan)


class LoopController(nn.Module):
    """Holds input-injection gates and the per-forward anchor (loop-entry hidden state)."""

    def __init__(self, max_iters: int, enabled: bool):
        super().__init__()
        self.enabled = enabled
        self.gates = nn.Parameter(torch.zeros(max_iters))  # zero-init => function preserving
        self.anchor: torch.Tensor | None = None


class LayerSlot(nn.Module):
    def __init__(self, layer: nn.Module, spec: SlotSpec, slot_idx: int, ctrl: LoopController):
        super().__init__()
        self.layer = layer
        self.spec = spec
        self.slot_idx = slot_idx
        # Plain attribute (not a submodule) so the controller is registered only once.
        object.__setattr__(self, "_ctrl", ctrl)

    def forward(self, hidden_states, *args, **kwargs):
        ctrl = self._ctrl
        if self.spec.loop_entry:
            if self.spec.loop_iter == 0:
                ctrl.anchor = hidden_states
            elif ctrl.enabled:
                gate = ctrl.gates[self.spec.loop_iter].to(hidden_states.dtype)
                hidden_states = hidden_states + gate * ctrl.anchor
        self.layer.self_attn.layer_idx = self.slot_idx  # one KV-cache entry per slot
        return self.layer(hidden_states, *args, **kwargs)


def apply_plan(model, plan: str, inject: bool = False, original_layers: nn.ModuleList | None = None):
    """Rewire ``model.model.layers`` according to ``plan``. Returns the original layer list.

    Call again with the returned list to re-plan the same weights (e.g. a different loop count).
    """
    base = model.model
    if original_layers is None:
        original_layers = nn.ModuleList(
            [m.layer if isinstance(m, LayerSlot) else m for m in base.layers]
        )
    slots = parse_plan(plan, len(original_layers))
    max_iters = max([s.loop_iter for s in slots] + [0]) + 1
    old_ctrl = getattr(base, "loop_ctrl", None)
    ctrl = LoopController(max(max_iters, 8), inject).to(next(model.parameters()).device)
    if old_ctrl is not None:  # keep trained gates when re-planning
        n = min(len(old_ctrl.gates), len(ctrl.gates))
        with torch.no_grad():
            ctrl.gates[:n] = old_ctrl.gates[:n]
        ctrl.enabled = inject or old_ctrl.enabled
    base.loop_ctrl = ctrl
    base.layers = nn.ModuleList(
        [LayerSlot(original_layers[s.layer], s, i, ctrl) for i, s in enumerate(slots)]
    )
    model.config.num_hidden_layers = len(slots)
    if getattr(model.config, "layer_types", None) is not None:
        if not hasattr(model, "_orig_layer_types"):
            model._orig_layer_types = list(model.config.layer_types)
        model.config.layer_types = [model._orig_layer_types[s.layer] for s in slots]
    return original_layers


def unique_layer_indices(plan: str, n_layers: int) -> list[int]:
    return sorted({s.layer for s in parse_plan(plan, n_layers)})
