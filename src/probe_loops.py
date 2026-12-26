"""Per-loop diagnostics for a looped model: does information erode across loop iterations?

For a plan with R loops, this reads the hidden state at the loop entry (loop 0) and at the exit
of each loop iteration k = 1..R, and fits two linear ridge probes on held-out text:

  * position R^2      predict each token's position in its block (0..seq_len-1)
  * token identity    map the state onto the input-embedding space and take the nearest
                      vocabulary embedding (cosine); accuracy = fraction equal to the input token

Probes are fitted on a deterministic random half of the blocks and scored on the other half
(split by block, so no token is in both). The split seed and exact block indices are stored in
the output, avoiding a confound with the source dataset's order. Features are z-scored with
training-half statistics, so one ridge strength is comparable across loops. It also records the
loss of the model run with k loops (the same test-time depth sweep train.py does), on the same
blocks.

Standalone: never modifies train.py, looped.py or runs/. Defaults to CPU so it can run while a
training job holds the GPU. It uses cached validation blocks in data/ when present; otherwise
train.build_blocks downloads the public WikiText-2 validation split and creates that cache.

Usage:
  python src/probe_loops.py --plan "0-11, (12-17)x2, 24-29" --loops 8 --out probes/surgery.json
  python src/probe_loops.py --model <dir from save_pretrained> --plan ... --loops 8 --out ...

--model takes any Hugging Face model id or directory holding the *un-looped* layer layout.
Injection gates are not loaded (no run saves them yet), so probe plain-loop models only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from looped import apply_plan, parse_plan, with_loops  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def loop_exit_slots(plan: str, n_layers: int) -> list[int]:
    """Slot index of the last layer of each loop iteration, in iteration order."""
    slots = parse_plan(plan, n_layers)
    return [i for i, s in enumerate(slots)
            if s.loop_iter >= 0 and (i + 1 == len(slots) or slots[i + 1].loop_iter != s.loop_iter)]


def split_block_indices(n_blocks: int, seed: int) -> tuple[list[int], list[int]]:
    """Return a deterministic, disjoint fit/score split at block granularity."""
    if n_blocks < 2:
        raise ValueError("need at least 2 blocks (half to fit, half to score)")
    order = torch.randperm(n_blocks, generator=torch.Generator().manual_seed(seed)).tolist()
    n_fit = n_blocks // 2
    return order[:n_fit], order[n_fit:]


def tensor_sha256(x: torch.Tensor) -> str:
    """Content hash for the exact token blocks used by a probe result."""
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def source_git_commit() -> str | None:
    """Best-effort source revision; absent when the checkout is not a Git worktree."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@torch.no_grad()
def collect_states(model, blocks: torch.Tensor, device, bs: int, exit_slots: list[int]):
    """Return [loop entry, exit of iteration 1, ..., exit of iteration R], each [N*T, d] fp32 CPU."""
    layers = model.model.layers
    bufs: dict[int, list[torch.Tensor]] = {i: [] for i in exit_slots}
    entry: list[torch.Tensor] = []

    def hook_for(i):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            bufs[i].append(h.float().cpu())
        return hook

    handles = [layers[i].register_forward_hook(hook_for(i)) for i in exit_slots]
    was_training = model.training
    model.eval()
    try:
        for j in range(0, len(blocks), bs):
            model(input_ids=blocks[j:j + bs].to(device), use_cache=False)
            entry.append(model.model.loop_ctrl.anchor.float().cpu())
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    d = entry[0].shape[-1]
    return [torch.cat(entry).reshape(-1, d)] + [torch.cat(bufs[i]).reshape(-1, d) for i in exit_slots]


def _ridge(Xtr, Ytr, lam: float):
    """Ridge on z-scored features; returns a predict(X) function. Float64 for a stable solve."""
    Xtr = Xtr.double(); Ytr = Ytr.double()
    mx, sx = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    my = Ytr.mean(0)
    Z = (Xtr - mx) / sx
    A = Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=Z.dtype)
    W = torch.linalg.solve(A, Z.T @ (Ytr - my))
    return lambda X: ((X.double() - mx) / sx) @ W + my


def position_r2(Xtr, pos_tr, Xte, pos_te, lam: float) -> float:
    pred = _ridge(Xtr, pos_tr.unsqueeze(1).float(), lam)(Xte).squeeze(1)
    y = pos_te.double()
    return (1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()).item()


def token_identity_acc(Xtr, ids_tr, Xte, ids_te, emb: torch.Tensor, lam: float,
                       chunk: int = 2048) -> float:
    E = emb.double()
    pred = _ridge(Xtr, E[ids_tr], lam)(Xte)
    En = torch.nn.functional.normalize(E, dim=1)
    hits = 0
    for i in range(0, len(pred), chunk):
        p = torch.nn.functional.normalize(pred[i:i + chunk], dim=1)
        hits += ((p @ En.T).argmax(1) == ids_te[i:i + chunk]).sum().item()
    return hits / len(ids_te)


@torch.no_grad()
def mean_loss(model, blocks: torch.Tensor, device, bs: int) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(blocks), bs):
        x = blocks[i:i + bs].to(device)
        n = x.numel() - x.shape[0]
        total += model(input_ids=x, labels=x, use_cache=False).loss.float().item() * n
        count += n
    return total / count


def probe(model, plan: str, loops: int, blocks: torch.Tensor, device, bs: int, lam: float,
          originals=None, split_seed: int = 0) -> dict:
    """Run every probe for loop depths 0..loops. ``plan`` may hold any loop count."""
    fit_indices, score_indices = split_block_indices(blocks.shape[0], split_seed)
    # Keep both partitions contiguous for the state-tensor split below, while retaining the
    # original indices in the returned metadata for independent auditing.
    blocks = blocks[fit_indices + score_indices]
    # apply_plan without original_layers on an already-looped model rebuilds the layer list from
    # the unrolled slots, so later indices point at the wrong weights. Refuse instead.
    if originals is None and getattr(model.model, "loop_ctrl", None) is not None:
        raise ValueError("model is already looped: pass the original layers returned by apply_plan")
    deep = with_loops(plan, loops)
    originals = apply_plan(model, deep, original_layers=originals)
    exits = loop_exit_slots(deep, len(originals))
    states = collect_states(model, blocks, device, bs, exits)

    n_tr = blocks.shape[0] // 2
    T = blocks.shape[1]
    split = n_tr * T
    ids = blocks.reshape(-1)
    pos = torch.arange(T).repeat(blocks.shape[0])
    emb = model.get_input_embeddings().weight.detach().float().cpu()

    rows = []
    for k, H in enumerate(states):
        rows.append({
            "loop": k,
            "position_r2": position_r2(H[:split], pos[:split], H[split:], pos[split:], lam),
            "token_identity_acc": token_identity_acc(H[:split], ids[:split], H[split:], ids[split:],
                                                     emb, lam),
        })
    sweep = {}
    for k in range(1, loops + 1):
        apply_plan(model, with_loops(plan, k), original_layers=originals)
        sweep[str(k)] = mean_loss(model, blocks, device, bs)
    apply_plan(model, plan, original_layers=originals)
    return {"probes": rows, "loop_sweep_loss": sweep,
            "split_seed": split_seed, "fit_block_indices": fit_indices,
            "score_block_indices": score_indices}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--plan", required=True, help='e.g. "0-11, (12-17)x2, 24-29"')
    ap.add_argument("--loops", type=int, default=8, help="deepest loop count to probe")
    ap.add_argument("--blocks", type=int, default=64, help="validation blocks used (half fit, half score)")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lam", type=float, default=10.0, help="ridge strength on z-scored features")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="seed for the deterministic block-level fit/score split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="JSON path; refuses to overwrite")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; pick a new path (results are never overwritten)")
    if "x" not in args.plan:
        sys.exit("plan has no looped group")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train import build_blocks  # cached blocks in data/, same as training

    t0 = time.time()
    torch.manual_seed(0)
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    blocks = build_blocks(tok, "validation", args.seq_len, ROOT / "data")[: args.blocks]
    res = probe(model, args.plan, args.loops, blocks, device, args.bs, args.lam,
                split_seed=args.split_seed)
    res = {"model": args.model, "plan": args.plan, "loops": args.loops, "blocks": int(blocks.shape[0]),
           "seq_len": args.seq_len, "lam": args.lam,
           "split": "validation[:blocks], deterministic random block split",
           "validation_blocks_sha256": tensor_sha256(blocks),
           "model_revision": getattr(model.config, "_commit_hash", None),
           "source_git_commit": source_git_commit(),
           "device": str(device), "torch": torch.__version__, **res,
           "seconds": time.time() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for r in res["probes"]:
        print(f"loop {r['loop']}: position R2 {r['position_r2']:.3f}  token acc {r['token_identity_acc']:.3f}")
    print("loss by loops:", {k: round(v, 4) for k, v in res["loop_sweep_loss"].items()})


if __name__ == "__main__":
    main()
