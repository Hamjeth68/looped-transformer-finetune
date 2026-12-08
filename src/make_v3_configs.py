"""Write the v3 configs from the stage-0 layer ranking and the stage-1 LR selection.

    python src/make_v3_configs.py --stage lr        # after src/layer_importance.py
    python src/make_v3_configs.py --stage confirm   # after the LR-selection runs (run_v3.sh does both)

Arms (names are fixed so src/paired.py --study v3 does not depend on which block is chosen):
    v3_drop_best       drop the block chosen by the preregistered rule (ledger/layer_importance.json)
    v3_loop_best       same drop, loop the k layers before it x2
    v3_drop_best_x125  v3_drop_best trained 1.25x the steps (matches the looped arm's layer FLOPs)
    v3_drop_ref        v1/v2 placement: drop 18-23           (skipped if the chosen block is 18-23)
    v3_loop_ref        v1/v2 placement: loop 12-17 x2, drop 18-23
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from v3_plans import drop_plan, loop_plan, select_lr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = ROOT / "configs" / "v3"

# Fixed by the v3 preregistration.
TRAIN_DATA = "wikitext-103-raw-v1"
STEPS = 3000
STEPS_X125 = 3750
LR_GRID = [2e-5, 5e-5, 1e-4, 2e-4]
LR_STEPS = 1000
LR_SEED = 100
DOWNSTREAM = ["arc_easy", "piqa", "hellaswag", "lambada"]
TUNED_ARMS = ["v3_drop_best", "v3_loop_best", "v3_drop_ref", "v3_loop_ref"]


def arms(importance: dict) -> dict[str, dict]:
    k, n = importance["k"], 30
    s_best = importance["chosen"]["start"]
    s_ref = importance["reference"]["start"] if importance.get("reference") else 18
    out = {
        "v3_drop_best": {"plan": drop_plan(s_best, k, n), "steps": STEPS},
        "v3_loop_best": {"plan": loop_plan(s_best, k, n), "steps": STEPS},
        "v3_drop_best_x125": {"plan": drop_plan(s_best, k, n), "steps": STEPS_X125,
                              "lr_from": "v3_drop_best"},
    }
    if s_best != s_ref:
        out["v3_drop_ref"] = {"plan": drop_plan(s_ref, k, n), "steps": STEPS}
        out["v3_loop_ref"] = {"plan": loop_plan(s_ref, k, n), "steps": STEPS}
    return out


def write_cfg(name: str, body: dict) -> Path:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG_DIR / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"base": "../base.yaml", "name": name, **body}, sort_keys=False))
    return path


def stage_lr(importance: dict) -> None:
    for name, a in arms(importance).items():
        common = {"plan": a["plan"], "train_data": TRAIN_DATA, "eval_every": 250}
        if name in TUNED_ARMS:
            write_cfg(f"{name}_lrsel", {**common, "steps": LR_STEPS, "final_val_full": True})
        write_cfg(name, {**common, "steps": a["steps"], "final_val_full": True,
                         "downstream": DOWNSTREAM, "lr": None})  # lr filled in by --stage confirm
    print(f"wrote {CFG_DIR}; LR grid {LR_GRID}, seed {LR_SEED}, {LR_STEPS} steps")


def stage_confirm(importance: dict) -> None:
    chosen: dict[str, dict] = {}
    for name in [n for n in arms(importance) if n in TUNED_ARMS]:
        res = {}
        for lr in LR_GRID:
            f = ROOT / "runs" / f"{name}_lrsel_lr{lr:g}_s{LR_SEED}" / "summary.json"
            if not f.exists():
                sys.exit(f"missing LR-selection run: {f}")
            res[lr] = json.loads(f.read_text())["final_val_loss"]
        chosen[name] = {"lr": select_lr(res), "val_loss_by_lr": {f"{k:g}": v for k, v in res.items()}}
    for name, a in arms(importance).items():
        lr = chosen[a.get("lr_from", name)]["lr"]
        path = CFG_DIR / f"{name}.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["lr"] = lr
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"{name}: lr {lr:g}")
    (ROOT / "ledger" / "v3_lr_selection.json").write_text(json.dumps(chosen, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lr", "confirm"], required=True)
    ap.add_argument("--importance", default=str(ROOT / "ledger" / "layer_importance.json"))
    args = ap.parse_args()
    importance = json.loads(Path(args.importance).read_text())
    (stage_lr if args.stage == "lr" else stage_confirm)(importance)


if __name__ == "__main__":
    main()
