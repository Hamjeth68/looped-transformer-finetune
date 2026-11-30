"""Preregistered paired analysis: does variant A have lower held-out loss than variant B?

Inputs are runs/<variant>_s<seed>/test_block_losses.json (mean NLL in nats of each 256-token
WikiText-2 test block). Runs with the same seed see the same training-data order, so A and B are
paired by seed and by test block.

Statistic:   delta = mean over seeds and blocks of (loss_A - loss_B)       (negative => A better)
Uncertainty: two-level bootstrap, resampling seeds with replacement and test blocks with a
             circular block bootstrap (contiguous groups of `group` blocks, so text from the same
             article stays together). The same resampled indices are used for A and B.
Decision:    with equivalence margin `delta_eq` (nats) and family size `m` (Bonferroni):
             "A better"    if the (1 - 0.05/m) CI lies entirely below 0
             "B better"    if it lies entirely above 0
             "equivalent"  if the (1 - 2*0.05/m) CI lies inside (-delta_eq, +delta_eq)   (TOST)
             "inconclusive" otherwise

    python src/paired.py                                   # all preregistered pairs found on disk
    python src/paired.py --a compress_loop2_1k --b compress_drop_1k
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Preregistered confirmatory family (budgets 1k, 3k); the 300-step pair is reported as exploratory.
CONFIRMATORY = [("compress_loop2_1k", "compress_drop_1k"), ("compress_loop2_3k", "compress_drop_3k")]
EXPLORATORY = [("compress_loop2", "compress_drop"), ("loop_r2", "full_ft"),
               ("compress_loop2", "full_ft"), ("compress_loop2_inject", "compress_loop2"),
               ("compress_loop2_inject_glr", "compress_loop2")]
# v2 (WikiText-103 training data, preregistered separately): one confirmatory test, m = 1.
STUDIES = {
    "v1": (CONFIRMATORY, EXPLORATORY, "paired_tests.json"),
    "v2": ([("compress_loop2_wt103_10k", "compress_drop_wt103_10k")],
           [("compress_loop2_wt103_10k", "full_ft_wt103_10k"),    # compute-matched (P2)
            ("compress_loop2_wt103_30k", "compress_drop_wt103_30k")], "paired_tests_v2.json"),
}


def load_block_losses(variant: str, runs_dir: Path = ROOT / "runs") -> dict[int, np.ndarray]:
    out = {}
    for f in sorted(runs_dir.glob(f"{variant}_s*/test_block_losses.json")):
        seed = f.parent.name.rsplit("_s", 1)[1]
        if seed.isdigit():
            out[int(seed)] = np.asarray(json.loads(f.read_text()), dtype=np.float64)
    return out


def circular_block_indices(rng: np.random.Generator, n: int, group: int, n_boot: int) -> np.ndarray:
    """[n_boot, n] indices: ceil(n/group) random starts, each extended to `group` consecutive blocks
    (wrapping around), concatenated and cut to length n."""
    k = -(-n // group)
    starts = rng.integers(0, n, size=(n_boot, k, 1))
    return ((starts + np.arange(group)) % n).reshape(n_boot, k * group)[:, :n]


def paired_bootstrap(diffs: np.ndarray, group: int = 8, n_boot: int = 10_000,
                     seed: int = 0) -> np.ndarray:
    """diffs: [S, N] per-seed, per-block loss differences. Returns [n_boot] resampled deltas."""
    rng = np.random.default_rng(seed)
    s, n = diffs.shape
    idx = circular_block_indices(rng, n, group, n_boot)                   # [B, N]
    per_seed = diffs[:, idx].mean(axis=2)                                  # [S, B]
    pick = rng.integers(0, s, size=(n_boot, s))                            # seeds with replacement
    return per_seed[pick, np.arange(n_boot)[:, None]].mean(axis=1)         # [B]


def decide(boot: np.ndarray, delta_eq: float, m: int) -> tuple[str, dict]:
    a = 0.05 / m
    lo, hi = np.quantile(boot, [a / 2, 1 - a / 2])
    tlo, thi = np.quantile(boot, [a, 1 - a])                               # TOST interval
    cis = {"ci_test": [float(lo), float(hi)], "ci_tost": [float(tlo), float(thi)],
           "ci_test_level": 1 - a, "ci_tost_level": 1 - 2 * a}
    if hi < 0:
        return "A better", cis
    if lo > 0:
        return "B better", cis
    if -delta_eq < tlo and thi < delta_eq:
        return "equivalent", cis
    return "inconclusive", cis


def compare(a: str, b: str, *, delta_eq: float = 0.02, m: int = 1, group: int = 8,
            n_boot: int = 10_000, runs_dir: Path = ROOT / "runs") -> dict | None:
    la, lb = load_block_losses(a, runs_dir), load_block_losses(b, runs_dir)
    seeds = sorted(set(la) & set(lb))
    if not seeds:
        return None
    diffs = np.stack([la[s] - lb[s] for s in seeds])
    boot = paired_bootstrap(diffs, group=group, n_boot=n_boot)
    verdict, cis = decide(boot, delta_eq, m)
    per_seed = []
    for i, s in enumerate(seeds):  # item-level CI within each seed (seed variance excluded)
        bs = paired_bootstrap(diffs[i:i + 1], group=group, n_boot=n_boot, seed=1 + s)
        per_seed.append({"seed": s, "delta": float(diffs[i].mean()),
                         "ci95": [float(x) for x in np.quantile(bs, [0.025, 0.975])]})
    return {"a": a, "b": b, "seeds": seeds, "n_blocks": int(diffs.shape[1]),
            "delta": float(diffs.mean()), "ppl_ratio": float(np.exp(diffs.mean())),
            "verdict": verdict, **cis, "per_seed": per_seed, "delta_eq": delta_eq,
            "family_size": m, "group": group, "n_boot": n_boot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a"); ap.add_argument("--b")
    ap.add_argument("--delta-eq", type=float, default=0.02)
    ap.add_argument("--study", choices=sorted(STUDIES), default="v1")
    ap.add_argument("--out", default=None, help="default: ledger/<study file>")
    args = ap.parse_args()

    if args.a and args.b:
        jobs = [(args.a, args.b, 1, "adhoc")]
    else:
        conf, expl, fname = STUDIES[args.study]
        args.out = args.out or str(ROOT / "ledger" / fname)
        jobs = ([(a, b, len(conf), "confirmatory") for a, b in conf]
                + [(a, b, 1, "exploratory") for a, b in expl])
    results = []
    for a, b, m, kind in jobs:
        r = compare(a, b, delta_eq=args.delta_eq, m=m)
        if r is None:
            continue
        r["kind"] = kind
        results.append(r)
        lo, hi = r["ci_test"]
        print(f"[{kind:12s}] {a} - {b}: delta {r['delta']:+.4f} nats "
              f"[{lo:+.4f}, {hi:+.4f}] ({r['ci_test_level']:.1%}), seeds {r['seeds']} -> {r['verdict']}")
    if not args.a:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
