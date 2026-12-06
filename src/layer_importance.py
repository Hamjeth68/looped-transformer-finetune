"""Rank which contiguous layer block is cheapest to remove, before any training (v3, stage 0).

For every candidate drop block of k layers (see v3_plans.candidate_starts) this records, on the
WikiText validation split of the *untouched* pretrained model:

  drop_val_loss        validation loss with the block removed, no training (the v3 selection rule)
  loop_val_loss        validation loss with the block removed and the k layers before it looped x2
  angular_distance     mean over tokens of arccos(cos(h_s, h_{s+k})) / pi, where h_l is the input
                       to layer l (Gromov et al. 2024, "The Unreasonable Ineffectiveness of the
                       Deeper Layers"); averaged over all tokens rather than the last one only
  block_influence      mean of 1 - cos(h_l, h_{l+1}) over the block's layers (ShortGPT-style)

It also writes the full [L+1, L+1] angular-distance matrix for a figure, and where the v1/v2
block (s = 18) ranks. Nothing is trained; this only reads the pretrained weights.

    python src/layer_importance.py                       # SmolLM2-135M, k = 6, 256 val blocks
    python src/layer_importance.py --val-blocks 16       # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from looped import apply_plan  # noqa: E402
from train import build_blocks, evaluate, pick_device  # noqa: E402
from v3_plans import candidate_starts, drop_plan, loop_plan, select_drop_block  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _first_tensor(x):
    return x[0] if isinstance(x, (tuple, list)) else x


@torch.no_grad()
def boundary_states(model, x: torch.Tensor) -> list[torch.Tensor]:
    """Hidden states at every layer boundary: [input to layer 0, ..., input to layer L-1, output of
    layer L-1], each [B, T, H]. Taken with hooks so the last one is *before* the final norm."""
    layers = model.model.layers
    states: list[torch.Tensor] = []

    def pre(_m, args, kwargs):
        states.append((args[0] if args else kwargs["hidden_states"]).float())

    def post(_m, _args, _kwargs, out):
        states.append(_first_tensor(out).float())

    handles = [l.register_forward_pre_hook(pre, with_kwargs=True) for l in layers]
    handles.append(layers[-1].register_forward_hook(post, with_kwargs=True))
    try:
        model(input_ids=x, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    if len(states) != len(layers) + 1:
        raise RuntimeError(f"captured {len(states)} states for {len(layers)} layers")
    return states


@torch.no_grad()
def angular_distance_matrix(model, blocks: torch.Tensor, device, bs: int) -> torch.Tensor:
    """[L+1, L+1] mean (over all tokens) of arccos(cos(h_i, h_j)) / pi."""
    n = model.config.num_hidden_layers + 1
    total = torch.zeros(n, n, dtype=torch.float64)
    count = 0
    for i in range(0, len(blocks), bs):
        x = blocks[i:i + bs].to(device)
        hs = torch.stack(boundary_states(model, x))                       # [n, B, T, H]
        hs = torch.nn.functional.normalize(hs.flatten(1, 2), dim=-1)       # [n, B*T, H]
        tok_major = hs.transpose(0, 1)                                     # [B*T, n, H]
        cos = (tok_major @ tok_major.transpose(1, 2)).clamp(-1.0, 1.0)     # [B*T, n, n]
        total += (torch.arccos(cos) / torch.pi).sum(0).cpu().double()
        count += hs.shape[1]
    return total / count


@torch.no_grad()
def block_influence(model, blocks: torch.Tensor, device, bs: int) -> list[float]:
    """Per layer l: mean over tokens of 1 - cos(input to l, output of l)."""
    n = model.config.num_hidden_layers
    total = torch.zeros(n, dtype=torch.float64)
    count = 0
    for i in range(0, len(blocks), bs):
        hs = torch.stack(boundary_states(model, blocks[i:i + bs].to(device))).flatten(1, 2)
        cos = torch.nn.functional.cosine_similarity(hs[:-1], hs[1:], dim=-1)  # [n, B*T]
        total += (1 - cos).sum(-1).cpu().double()
        count += hs.shape[1]
    return (total / count).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--k", type=int, default=6, help="block size (layers removed / looped)")
    ap.add_argument("--val-blocks", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--reference-start", type=int, default=18, help="v1/v2 drop block start")
    ap.add_argument("--out", default=str(ROOT / "ledger" / "layer_importance.json"))
    args = ap.parse_args()

    torch.manual_seed(0)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    n_layers = model.config.num_hidden_layers
    val = build_blocks(tok, "validation", 256, ROOT / "data")[: args.val_blocks]

    base_loss = evaluate(model, val, device, args.bs)
    ad = angular_distance_matrix(model, val, device, args.bs)
    bi = block_influence(model, val, device, args.bs)

    originals = None
    cands = []
    for s in candidate_starts(args.k, n_layers):
        dp, lp = drop_plan(s, args.k, n_layers), loop_plan(s, args.k, n_layers)
        originals = apply_plan(model, dp, original_layers=originals)
        d_loss = evaluate(model, val, device, args.bs)
        apply_plan(model, lp, original_layers=originals)
        l_loss = evaluate(model, val, device, args.bs)
        cands.append({"start": s, "layers": [s, s + args.k - 1], "drop_plan": dp, "loop_plan": lp,
                      "drop_val_loss": d_loss, "loop_val_loss": l_loss,
                      "angular_distance": float(ad[s, s + args.k]),
                      "block_influence": float(sum(bi[s:s + args.k]) / args.k)})
        print(f"drop {s:2d}-{s + args.k - 1:2d}: drop {d_loss:.4f}  loop {l_loss:.4f}  "
              f"angdist {ad[s, s + args.k]:.4f}", flush=True)
    apply_plan(model, f"0-{n_layers - 1}", original_layers=originals)

    chosen = select_drop_block(cands)
    by_loss = sorted(cands, key=lambda c: c["drop_val_loss"])
    by_ad = sorted(cands, key=lambda c: c["angular_distance"])
    ref = next((c for c in cands if c["start"] == args.reference_start), None)
    out = {
        "_note": "Stage 0 of v3: no training. Selection rule (preregistered): lowest drop_val_loss; "
                 "ties by angular_distance, then start.",
        "model": args.model, "k": args.k, "val_blocks": len(val), "device": str(device),
        "pretrained_val_loss": base_loss,
        "chosen": chosen,
        "reference": ref,
        "reference_rank_by_drop_loss": by_loss.index(ref) + 1 if ref else None,
        "reference_rank_by_angular_distance": by_ad.index(ref) + 1 if ref else None,
        "n_candidates": len(cands),
        "candidates": cands,
        "block_influence_per_layer": bi,
        "angular_distance_matrix": ad.tolist(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"chosen drop block {chosen['layers']} (val loss {chosen['drop_val_loss']:.4f}); "
          f"v1 block s={args.reference_start} ranks {out['reference_rank_by_drop_loss']}/{len(cands)} "
          f"by drop loss, {out['reference_rank_by_angular_distance']}/{len(cands)} by angular distance "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
