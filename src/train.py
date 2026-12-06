"""Fine-tune a (optionally looped) pretrained LM on WikiText-2 and log everything.

Usage:
    python src/train.py --config configs/loop_r2.yaml [--seed 1] [--steps 400]

Outputs go to runs/<name>_s<seed>/ :
    metrics.jsonl   per-step train loss, lr, grad-norm; periodic val loss/ppl
    summary.json    final test loss/ppl, params, weight-change per layer, loop sweep, timings
    samples.txt     greedy generations before/after fine-tuning
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from looped import apply_plan, unique_layer_indices, with_loops  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "The history of the Roman Empire",
    "In mathematics, a prime number is",
    "The film was released in",
]


def set_seed(seed: int) -> None:
    random.seed(seed); torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_blocks(tok, split: str, seq_len: int, cache_dir: Path,
                 subset: str = "wikitext-2-raw-v1") -> torch.Tensor:
    """Tokenise a WikiText split, concatenate, and cut into [N, seq_len] blocks (cached).

    WikiText-2 is tokenised as one string (unchanged from v1, so cached blocks stay identical).
    Larger subsets (wikitext-103-raw-v1, v2 budget study) are tokenised in chunks of whole lines.
    WikiText-2 and WikiText-103 share the same validation and test articles.
    """
    prefix = "wikitext2" if subset == "wikitext-2-raw-v1" else subset.replace("-raw-v1", "").replace("-", "")
    cache = cache_dir / f"{prefix}_{split}_{seq_len}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)
    ds = load_dataset("Salesforce/wikitext", subset, split=split)
    blocks = blocks_from_lines(tok, ds["text"], seq_len, chunked=subset != "wikitext-2-raw-v1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(blocks, cache)
    return blocks


def blocks_from_lines(tok, lines: list[str], seq_len: int, chunked: bool) -> torch.Tensor:
    """Concatenate text lines, tokenise, and cut into [N, seq_len] blocks."""
    if not chunked:  # v1 WikiText-2 path: one string
        ids = tok("".join(lines), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    else:            # large corpora: chunks of 20k whole lines
        chunks = []
        for i in range(0, len(lines), 20_000):
            enc = tok("".join(lines[i:i + 20_000]), add_special_tokens=False)["input_ids"]
            chunks.append(torch.tensor(enc, dtype=torch.long))
        ids = torch.cat(chunks)
    n = (len(ids) // seq_len) * seq_len
    return ids[:n].view(-1, seq_len).contiguous()


@torch.no_grad()
def evaluate(model, blocks: torch.Tensor, device, bs: int) -> float:
    """Token-weighted mean next-token cross-entropy (nats) over all blocks."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(blocks), bs):
        x = blocks[i:i + bs].to(device)
        out = model(input_ids=x, labels=x, use_cache=False)
        n_tok = x.numel() - x.shape[0]  # labels are shifted by one inside the model
        total += out.loss.float().item() * n_tok
        count += n_tok
    model.train()
    return total / count


@torch.no_grad()
def evaluate_per_block(model, blocks: torch.Tensor, device, bs: int) -> torch.Tensor:
    """Mean next-token cross-entropy (nats) of each block, shape [N].

    All blocks have the same length, so the plain mean of this vector equals the token-weighted
    mean returned by evaluate(). Kept per block for paired tests between variants."""
    model.eval()
    out = []
    for i in range(0, len(blocks), bs):
        x = blocks[i:i + bs].to(device)
        logits = model(input_ids=x, use_cache=False).logits.float()
        nll = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        out.append(nll.view(x.size(0), -1).mean(1).cpu())
    model.train()
    return torch.cat(out)


@torch.no_grad()
def generate_samples(model, tok, device, max_new_tokens: int = 40) -> list[str]:
    model.eval()
    outs = []
    for p in PROMPTS:
        enc = tok(p, return_tensors="pt").to(device)
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(g[0], skip_special_tokens=True))
    model.train()
    return outs


def layer_param_norms(layers, idxs) -> dict[int, torch.Tensor]:
    return {i: torch.cat([p.detach().float().flatten().cpu() for p in layers[i].parameters()])
            for i in idxs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="override config steps")
    ap.add_argument("--eval-blocks", type=int, default=None, help="cap test blocks (smoke tests)")
    ap.add_argument("--lr", type=float, default=None,
                    help="override config lr; the run name gets an _lr<value> suffix (v3 LR selection)")
    ap.add_argument("--downstream-limit", type=int, default=None, help="cap items per task (smoke)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    if "base" in cfg:  # shallow inheritance: experiment file overrides base file
        cfg = {**yaml.safe_load((cfg_path.parent / cfg.pop("base")).read_text()), **cfg}
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.lr is not None:
        cfg["lr"] = args.lr
        cfg["name"] = f"{cfg['name']}_lr{args.lr:g}"
    if cfg.get("lr") is None:
        sys.exit(f"{cfg_path}: lr is not set (v3 configs get it from make_v3_configs.py --stage confirm)")
    name = f"{cfg['name']}_s{args.seed}"
    out_dir = ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**cfg, "seed": args.seed}, indent=2))

    set_seed(args.seed)
    device = pick_device()
    dtype = torch.float32  # fp32 on MPS for stable loss comparisons across variants

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype).to(device)
    n_orig = model.config.num_hidden_layers

    seq_len = cfg["seq_len"]
    data_dir = ROOT / "data"
    train_data = cfg.get("train_data", "wikitext-2-raw-v1")
    train_blocks = build_blocks(tok, "train", seq_len, data_dir, subset=train_data)
    val_blocks = build_blocks(tok, "validation", seq_len, data_dir)
    test_blocks = build_blocks(tok, "test", seq_len, data_dir)
    val_sub = val_blocks[: cfg.get("val_blocks", 128)]
    if args.eval_blocks:
        test_blocks = test_blocks[: args.eval_blocks]

    bs, ebs = cfg["batch_size"], cfg.get("eval_batch_size", 16)
    log = (out_dir / "metrics.jsonl").open("w")

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n"); log.flush()

    # --- zero-shot numbers for the untouched pretrained model -------------------------------
    t0 = time.time()
    pre_test_loss = evaluate(model, test_blocks, device, ebs)
    samples_before = generate_samples(model, tok, device)

    # --- surgery ------------------------------------------------------------------------------
    plan = cfg["plan"]
    originals = apply_plan(model, plan, inject=cfg.get("inject", False))
    used = unique_layer_indices(plan, n_orig)
    if cfg.get("drop_unused", True):
        # Dropped layers must not count as parameters or receive optimizer state.
        for i in set(range(n_orig)) - set(used):
            for p in originals[i].parameters():
                p.requires_grad_(False)
    surg_test_loss = evaluate(model, test_blocks, device, ebs)  # right after surgery, no training
    w0 = layer_param_norms(originals, used)

    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    n_layer_params = sum(p.numel() for i in used for p in originals[i].parameters())
    print(f"[{name}] device={device} plan='{plan}' depth={model.config.num_hidden_layers} "
          f"trainable={n_params/1e6:.1f}M zero-shot test loss={pre_test_loss:.4f} "
          f"after-surgery={surg_test_loss:.4f}", flush=True)

    # Optional separate LR for the scalar injection gates (a shared LR of ~5e-5 barely moves them).
    gate_p = model.model.loop_ctrl.gates
    gate_lr = cfg.get("gate_lr")
    groups = ([{"params": [p for p in params if p is not gate_p], "lr_scale": 1.0},
               {"params": [gate_p], "lr_scale": gate_lr / cfg["lr"]}]
              if gate_lr and gate_p.requires_grad else [{"params": params, "lr_scale": 1.0}])
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                            betas=(0.9, 0.95))
    steps, warm = cfg["steps"], cfg.get("warmup", 30)

    def lr_at(s: int) -> float:
        if s < warm:
            return cfg["lr"] * (s + 1) / warm
        frac = (s - warm) / max(1, steps - warm)
        return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(train_blocks), generator=g)
    ptr = 0
    model.train()
    t_train = time.time()
    for step in range(steps):
        if ptr + bs > len(order):
            order = torch.randperm(len(train_blocks), generator=g); ptr = 0
        x = train_blocks[order[ptr:ptr + bs]].to(device); ptr += bs
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step) * gparam["lr_scale"]
        loss = model(input_ids=x, labels=x, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0)).item()
        opt.step()
        rec = {"step": step, "train_loss": loss.item(), "lr": lr_at(step), "grad_norm": gnorm}
        if (step + 1) % cfg.get("eval_every", 50) == 0 or step == steps - 1:
            vl = evaluate(model, val_sub, device, ebs)
            rec.update(val_loss=vl, val_ppl=math.exp(vl))
            print(f"[{name}] step {step+1}/{steps} train {loss.item():.4f} val {vl:.4f} "
                  f"ppl {math.exp(vl):.2f} gnorm {gnorm:.2f}", flush=True)
        emit(rec)
    train_secs = time.time() - t_train

    # --- final evaluation ---------------------------------------------------------------------
    test_block_losses = evaluate_per_block(model, test_blocks, device, ebs)
    test_loss = test_block_losses.mean().item()
    (out_dir / "test_block_losses.json").write_text(json.dumps(test_block_losses.tolist()))
    w1 =layer_param_norms(originals, used)
    weight_change = {str(i): ((w1[i] - w0[i]).norm() / w0[i].norm()).item() for i in used}
    samples_after = generate_samples(model, tok, device)

    # Test-time depth sweep: same trained weights, different loop counts.
    sweep = {}
    if "x" in plan and cfg.get("sweep_loops"):
        for r in cfg["sweep_loops"]:
            apply_plan(model, with_loops(plan, r), original_layers=originals)
            sweep[str(r)] = evaluate(model, val_sub, device, ebs)
        apply_plan(model, plan, original_layers=originals)

    # v3 additions, off unless the config asks for them (v1/v2 configs are unaffected).
    final_val_loss = (evaluate(model, val_blocks, device, ebs)  # full validation split (LR selection)
                      if cfg.get("final_val_full") else None)
    downstream = {}
    if cfg.get("downstream"):
        from downstream import run_tasks
        downstream = run_tasks(model, tok, list(cfg["downstream"]), device, out_dir, ebs,
                               args.downstream_limit)

    gates = model.model.loop_ctrl.gates.detach().cpu().tolist()
    summary = {
        "name": name, "train_data": train_data, "plan": plan, "inject": cfg.get("inject", False), "seed": args.seed,
        "effective_depth": model.config.num_hidden_layers,
        "unique_layers": len(used), "layer_params_M": n_layer_params / 1e6,
        "trainable_params_M": n_params / 1e6,
        "zero_shot_test_loss": pre_test_loss, "zero_shot_test_ppl": math.exp(pre_test_loss),
        "after_surgery_test_loss": surg_test_loss,
        "after_surgery_test_ppl": math.exp(surg_test_loss),
        "test_loss": test_loss, "test_ppl": math.exp(test_loss),
        "test_tokens": int(test_blocks.numel()), "train_tokens_seen": steps * bs * seq_len,
        "weight_change_rel": weight_change, "loop_sweep_val_loss": sweep,
        "lr": cfg["lr"], "final_val_loss": final_val_loss, "downstream": downstream or None,
        "injection_gates": gates if cfg.get("inject") else None,
        "train_seconds": train_secs, "total_seconds": time.time() - t0,
        "device": str(device), "torch": torch.__version__,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "samples.txt").open("w") as f:
        for b, a in zip(samples_before, samples_after):
            f.write(f"BEFORE: {b}\nAFTER : {a}\n\n")
    print(f"[{name}] DONE test loss {test_loss:.4f} ppl {math.exp(test_loss):.2f} "
          f"({train_secs:.0f}s train)", flush=True)


if __name__ == "__main__":
    main()
