"""Zero-shot downstream evaluation with per-item outputs, for paired tests between variants (v3).

Scoring follows the lm-evaluation-harness conventions for these tasks (log-likelihood of each
answer continuation given the prompt; ``acc`` = argmax of summed log-prob, ``acc_norm`` = argmax of
log-prob divided by the answer's length in characters; LAMBADA = greedy match of the last word).
It is implemented here rather than through lm-eval so the looped model needs no wrapper and every
variant is scored by identical code. Absolute numbers may differ slightly from lm-eval's; paired
differences between our own variants are what the v3 analysis uses.

Each task writes one record per item, in dataset order, so two runs can be paired item by item:
    runs/<run>/downstream_<task>.json  {"task", "n", "acc", "acc_norm", "primary", "items": [...]}
    runs/<run>/item_errors_<task>.json [0/1 ...]   1 - primary metric, for src/paired.py

Used from train.py (config key ``downstream: [arc_easy, piqa, hellaswag, lambada]``) so no
checkpoint has to be saved, or stand-alone on the untouched pretrained model:
    python src/downstream.py --pretrained --tasks arc_easy --limit 50
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Dataset IDs, configs and splits. Hub names change over time: check each one loads on first use.
TASKS = {
    "arc_easy":  {"path": "allenai/ai2_arc", "name": "ARC-Easy", "split": "test", "primary": "acc_norm"},
    "piqa":      {"path": "baber/piqa", "name": None, "split": "validation", "primary": "acc_norm"},
    "hellaswag": {"path": "Rowan/hellaswag", "name": None, "split": "validation", "primary": "acc_norm"},
    "lambada":   {"path": "EleutherAI/lambada_openai", "name": "default", "split": "test", "primary": "acc"},
}


# --- prompt construction (pure, no torch) -------------------------------------------------------

def hellaswag_preprocess(text: str) -> str:
    """lm-eval's HellaSwag cleanup."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def build_items(task: str, rows) -> list[dict]:
    """Rows of the HF dataset -> [{"context", "choices", "gold"}] (LAMBADA: one choice, gold 0)."""
    items = []
    for r in rows:
        if task == "arc_easy":
            labels = list(r["choices"]["label"])
            items.append({"context": f"Question: {r['question']}\nAnswer:",
                          "choices": [" " + t for t in r["choices"]["text"]],
                          "gold": labels.index(r["answerKey"])})
        elif task == "piqa":
            items.append({"context": f"Question: {r['goal']}\nAnswer:",
                          "choices": [" " + r["sol1"], " " + r["sol2"]], "gold": int(r["label"])})
        elif task == "hellaswag":
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            items.append({"context": hellaswag_preprocess(r["activity_label"] + ": " + ctx),
                          "choices": [" " + hellaswag_preprocess(e) for e in r["endings"]],
                          "gold": int(r["label"])})
        elif task == "lambada":
            ctx, last = r["text"].strip().rsplit(" ", 1)
            items.append({"context": ctx, "choices": [" " + last], "gold": 0})
        else:
            raise ValueError(f"unknown task {task!r}")
    return items


def score_item(logprobs: list[float], choices: list[str], gold: int) -> dict:
    """acc / acc_norm for one multiple-choice item from summed continuation log-probs."""
    pred = max(range(len(choices)), key=lambda i: logprobs[i])
    norm = [lp / max(1, len(c)) for lp, c in zip(logprobs, choices)]
    pred_n = max(range(len(choices)), key=lambda i: norm[i])
    return {"acc": int(pred == gold), "acc_norm": int(pred_n == gold), "pred": pred, "pred_norm": pred_n}


# --- model scoring --------------------------------------------------------------------------------

def continuation_scores(model, tok, pairs: list[tuple[str, str]], device, bs: int = 16,
                        max_len: int = 2048) -> list[tuple[float, bool]]:
    """For each (context, continuation): (summed log-prob of the continuation tokens, whether
    greedy decoding reproduces all of them). Context and continuation are tokenised separately
    and concatenated, as lm-eval does; long inputs are truncated from the left."""
    import torch

    prefix = [tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id]
    seqs = []
    for ctx, cont in pairs:
        c_ids = tok(ctx, add_special_tokens=False)["input_ids"] or prefix
        a_ids = tok(cont, add_special_tokens=False)["input_ids"]
        if not a_ids:
            raise ValueError(f"empty continuation for {cont!r}")
        seqs.append(((c_ids + a_ids)[-max_len:], len(a_ids)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Longest first keeps padding low; results are put back in input order.
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
    out: list[tuple[float, bool] | None] = [None] * len(seqs)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            width = max(len(seqs[i][0]) for i in idx)
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                s = seqs[i][0]
                ids[r, :len(s)] = torch.tensor(s)
                mask[r, :len(s)] = 1
            logp = torch.log_softmax(
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
                .logits.float(), dim=-1).cpu()
            for r, i in enumerate(idx):
                s, n_a = seqs[i]
                pos = torch.arange(len(s) - n_a - 1, len(s) - 1)           # positions predicting the answer
                tgt = torch.tensor(s[-n_a:])
                lp = logp[r, pos, tgt].sum().item()
                greedy = bool((logp[r, pos].argmax(-1) == tgt).all())
                out[i] = (lp, greedy)
    if was_training:
        model.train()
    return out  # type: ignore[return-value]


def load_task(task: str, limit: int | None = None) -> list[dict]:
    from datasets import load_dataset

    spec = TASKS[task]
    ds = load_dataset(spec["path"], spec["name"], split=spec["split"])
    rows = ds.select(range(min(limit, len(ds)))) if limit else ds
    return build_items(task, rows)


def evaluate_task(model, tok, task: str, device, bs: int = 16, limit: int | None = None) -> dict:
    items = load_task(task, limit)
    pairs = [(it["context"], c) for it in items for c in it["choices"]]
    scores = continuation_scores(model, tok, pairs, device, bs)
    recs, k = [], 0
    for it in items:
        n = len(it["choices"])
        lps = [scores[k + j][0] for j in range(n)]
        if task == "lambada":
            rec = {"acc": int(scores[k][1]), "logprob": lps[0]}
        else:
            rec = {**score_item(lps, it["choices"], it["gold"]), "logprobs": lps}
        recs.append(rec)
        k += n
    primary = TASKS[task]["primary"]
    res = {"task": task, "dataset": TASKS[task], "n": len(recs),
           "acc": sum(r["acc"] for r in recs) / len(recs), "primary": primary, "items": recs}
    if task != "lambada":
        res["acc_norm"] = sum(r["acc_norm"] for r in recs) / len(recs)
    return res


def write_results(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    task, primary = res["task"], res["primary"]
    (out_dir / f"downstream_{task}.json").write_text(json.dumps(res))
    (out_dir / f"item_errors_{task}.json").write_text(json.dumps([1 - r[primary] for r in res["items"]]))


def run_tasks(model, tok, tasks: list[str], device, out_dir: Path, bs: int = 16,
              limit: int | None = None) -> dict[str, float]:
    summary = {}
    for t in tasks:
        res = evaluate_task(model, tok, t, device, bs, limit)
        write_results(res, out_dir)
        summary[t] = res[res["primary"]]
        print(f"[downstream] {t}: {res['primary']} {summary[t]:.4f} (n={res['n']})", flush=True)
    return summary


def main() -> None:
    import argparse
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).parent))
    from train import pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", action="store_true", help="score the untouched pretrained model")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default=None, help="default runs/pretrained_downstream")
    args = ap.parse_args()
    if not args.pretrained:
        ap.error("trained variants are scored inside train.py (config key 'downstream'); "
                 "use --pretrained for the untouched reference model")
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    out = Path(args.out) if args.out else ROOT / "runs" / "pretrained_downstream"
    run_tasks(model, tok, args.tasks.split(","), device, out, args.bs, args.limit)


if __name__ == "__main__":
    main()
