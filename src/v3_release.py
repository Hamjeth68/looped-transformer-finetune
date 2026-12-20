"""Generate additive v3 release inventory and manuscript inputs from retained evidence."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS, LEDGER, PAPER = ROOT / "runs", ROOT / "ledger", ROOT / "paper"
ARMS = {"v3_drop_best": 3000, "v3_loop_best": 3000, "v3_drop_best_x125": 3750,
        "v3_drop_ref": 3000, "v3_loop_ref": 3000}
LRS = (2e-5, 5e-5, 1e-4, 2e-4)
TASKS = ("arc_easy", "piqa", "hellaswag", "lambada")


def read_json(path: Path):
    return json.loads(path.read_text())


def commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def add_missing(path: Path, missing: list[str]) -> bool:
    if path.is_file():
        return True
    missing.append(str(path.relative_to(ROOT)))
    return False


def registered_doi(path: Path, missing: list[str]) -> tuple[str | None, int]:
    """Extract the one DOI from an append-only runner log without rewriting that log."""
    if not path.is_file():
        add_missing(path, missing)
        return None, 0
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    found = sorted(set(re.findall(r"10\.5281/zenodo\.\d+", "\n".join(lines))))
    if len(found) != 1:
        missing.append(f"{path.relative_to(ROOT)}: expected exactly one distinct Zenodo DOI")
        return None, len(lines)
    return found[0], len(lines)


def make_inventory() -> dict:
    """Validate the preregistered v3 layout without altering any run artifact."""
    missing: list[str] = []
    final = {}
    for arm, expected_steps in ARMS.items():
        rows = []
        for seed in range(3):
            run = RUNS / f"{arm}_s{seed}"
            files = ["config.json", "metrics.jsonl", "summary.json", "test_block_losses.json"]
            files += [f"item_errors_{task}.json" for task in TASKS]
            complete = all(add_missing(run / name, missing) for name in files)
            cfg = read_json(run / "config.json") if (run / "config.json").is_file() else {}
            if cfg.get("steps") != expected_steps:
                missing.append(f"{run.relative_to(ROOT)}: expected {expected_steps} steps")
            rows.append({"seed": seed, "run": str(run.relative_to(ROOT)), "complete": complete,
                         "steps": cfg.get("steps"), "lr": cfg.get("lr"), "plan": cfg.get("plan")})
        final[arm] = rows
    lr_runs = {}
    for arm in ("v3_drop_best", "v3_loop_best", "v3_drop_ref", "v3_loop_ref"):
        rows = []
        for lr in LRS:
            run = RUNS / f"{arm}_lrsel_lr{lr:g}_s100"
            complete = all(add_missing(run / name, missing) for name in ("config.json", "metrics.jsonl", "summary.json"))
            rows.append({"lr": lr, "run": str(run.relative_to(ROOT)), "complete": complete})
        lr_runs[arm] = rows
    aborted = ROOT / "runs_superseded" / "v3_drop_best_x125_s2_aborted_step946"
    preserved = [str(p.relative_to(ROOT)) for p in sorted(aborted.glob("*")) if p.is_file()]
    if not preserved:
        missing.append("preserved aborted v3_drop_best_x125_s2 run")
    add_missing(LEDGER / "run_notes.md", missing)
    doi_path = RUNS / "v3_prereg_doi.txt"
    doi, doi_log_lines = registered_doi(doi_path, missing)
    return {"schema_version": 1, "study": "v3 fairness follow-up",
            "status": "complete" if not missing else "incomplete",
            "registered_source_commit": "bd252d5c42cb4158645f440089c2c81c50ff8f8d",
            "release_source_commit": commit(),
            "preregistration_doi": doi,
            "preregistration_doi_log_lines": doi_log_lines,
            "final_runs": final, "lr_selection_runs": lr_runs,
            "preserved_aborted_attempt": {"run": str(aborted.relative_to(ROOT)), "files": preserved,
                                           "disposition": "Rerun from step 0 with the same config and seed; see ledger/run_notes.md."},
            "missing_or_invalid": missing,
            "limitation": "Run directories do not record a source commit; disclose this provenance gap in the release."}


def find(results: list[dict], a: str, b: str, outcome: str = "test_block_losses.json") -> dict:
    for result in results:
        if (result["a"], result["b"], result["outcome"]) == (a, b, outcome):
            return result
    raise ValueError(f"missing paired result {a} vs {b}: {outcome}")


def command(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def result_macros(prefix: str, result: dict) -> list[str]:
    lo, hi = result["ci_test"]
    tlo, thi = result["ci_tost"]
    return [command(prefix + "Delta", f"{result['delta']:+.4f}"),
            command(prefix + "CI", f"[{lo:+.4f}, {hi:+.4f}]"),
            command(prefix + "TOST", f"[{tlo:+.4f}, {thi:+.4f}]"),
            command(prefix + "Verdict", result["verdict"]),
            command(prefix + "PplPct", f"{100 * (result['ppl_ratio'] - 1):+.2f}\\%")]


def make_tex(inventory: dict, results: list[dict], importance: dict, selection: dict) -> tuple[str, str]:
    h1 = find(results, "v3_loop_best", "v3_drop_best")
    h2 = find(results, "v3_loop_best", "v3_drop_best_x125")
    ref = find(results, "v3_loop_ref", "v3_drop_ref")
    chosen = importance["chosen"]
    lines = ["% AUTO-GENERATED by src/v3_release.py -- do not edit by hand.",
             command("vthreeStatus", inventory["status"]),
             command("vthreeSelectedStart", str(chosen["start"])),
             command("vthreeSelectedLayers", f"{chosen['layers'][0]}--{chosen['layers'][1]}"),
             command("vthreeMargin", f"{h1['delta_eq']:.2f}"),
             command("vthreeLrDrop", f"{selection['v3_drop_best']['lr']:g}"),
             command("vthreeLrLoop", f"{selection['v3_loop_best']['lr']:g}")]
    lines += result_macros("vthreeHone", h1) + result_macros("vthreeHtwo", h2) + result_macros("vthreeRef", ref)
    table = ["% AUTO-GENERATED by src/v3_release.py", "\\begin{tabular}{llrrl}", "\\toprule",
             "Comparison & Status & $\\Delta$ & Test interval & Verdict " + r"\\", "\\midrule"]
    for label, result, status in (("H1: loop best -- drop best", h1, "confirmatory"),
                                  ("H2: loop best -- drop best 1.25x", h2, "confirmatory"),
                                  ("Reference: loop -- drop", ref, "exploratory")):
        lo, hi = result["ci_test"]
        table.append(f"{label} & {status} & ${result['delta']:+.4f}$ & $[{lo:+.4f}, {hi:+.4f}]$ & {result['verdict']} " + r"\\")
    table += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n", "\n".join(table) + "\n"


def make_zenodo_metadata(results: list[dict]) -> dict:
    """Metadata for a separate v3 result record, never a silent replacement for v1."""
    h1 = find(results, "v3_loop_best", "v3_drop_best")
    h2 = find(results, "v3_loop_best", "v3_drop_best_x125")
    h1lo, h1hi = h1["ci_test"]
    h2lo, h2hi = h2["ci_test"]
    description = (
        "Preregistered fairness follow-up to Loop or Drop? This study selected the least-damaging "
        "six-layer removal block before training, selected each arm's learning rate on validation "
        "data, and compared parameter-matched and training-compute-matched controls. In the "
        f"parameter-matched primary comparison, loop minus drop loss was {h1['delta']:+.4f} nats "
        f"(97.5% interval [{h1lo:+.4f}, {h1hi:+.4f}]), favoring the drop-only arm. Against the "
        f"drop-only arm trained for 1.25 times as many steps, the difference was {h2['delta']:+.4f} "
        f"nats (97.5% interval [{h2lo:+.4f}, {h2hi:+.4f}]), favoring the looped arm. Both effects "
        "are inside the preregistered practical margin of plus or minus 0.02 nats. This record is "
        "a separate v3 result report, not a replacement for the original v1 paper."
    )
    return {
        "metadata": {
            "upload_type": "publication", "publication_type": "preprint",
            "title": "Loop or Drop? v3 Fairness Follow-Up: Layer Selection, Learning-Rate Selection, and Training-Compute Matching",
            "creators": [{"name": "Misree, Hamjeth", "affiliation": "Independent researcher",
                          "orcid": "0009-0008-2548-6920"}],
            "description": description, "access_right": "open", "license": "cc-by-4.0",
            "keywords": ["looped transformers", "recurrent depth", "layer pruning", "preregistration",
                         "reproducibility", "language models", "SmolLM2"],
            "related_identifiers": [
                {"identifier": "10.5281/zenodo.24886037", "relation": "isSupplementTo", "resource_type": "publication-other"},
                {"identifier": "10.5281/zenodo.24665636", "relation": "isSupplementTo", "resource_type": "publication-preprint"},
            ],
            "version": "1.0",
            "publisher": "Zenodo",  # required by Zenodo for DOI registration
        },
        "publication_note": "Create a new Zenodo record for the v3 report; do not overwrite or relabel the v1 paper record.",
    }


def main() -> None:
    inv = make_inventory()
    if inv["status"] != "complete":
        raise SystemExit("v3 inventory incomplete: " + "; ".join(inv["missing_or_invalid"]))
    results = read_json(LEDGER / "paired_tests_v3.json")
    numbers, table = make_tex(inv, results, read_json(LEDGER / "layer_importance.json"),
                              read_json(LEDGER / "v3_lr_selection.json"))
    (LEDGER / "v3_run_inventory.json").write_text(json.dumps(inv, indent=2) + "\n")
    (PAPER / "v3_numbers.tex").write_text(numbers)
    (PAPER / "v3_results_table.tex").write_text(table)
    (PAPER / "v3_zenodo_metadata.json").write_text(json.dumps(make_zenodo_metadata(results), indent=2) + "\n")
    print("wrote v3 inventory, generated report inputs, and Zenodo metadata")


if __name__ == "__main__":
    main()
