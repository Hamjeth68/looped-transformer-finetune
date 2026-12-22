"""Command-line interface for the non-executing SurgeryBench MVP."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from .execution import prepare_execution, run_execution
from .planning import ComparisonRequest, build_plan, parse_seeds, parse_variants


EXAMPLE_TASK: dict[str, Any] = {
    "dataset": "wikitext-2-raw-v1",
    "num_layers": 30,
    "drop_start": 18,
    "block_size": 6,
    "training": {"steps": 1000, "lr": 5.0e-5, "seq_len": 256, "batch_size": 8},
}


def load_task(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"task config does not exist: {path}; create it with `surgerybench init {path}`")
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in task config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("task config must be a YAML mapping")
    return data


def output_path(plan: dict[str, Any], output_dir: Path) -> Path:
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()[:12]
    stamp = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return output_dir / f"comparison-plan-{stamp}-{digest}.json"


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.task)
    if path.exists():
        raise ValueError(f"refusing to overwrite existing task config: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(EXAMPLE_TASK, sort_keys=False))
    print(f"Created {path}. Review layer geometry and training values before planning a comparison.")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    request = ComparisonRequest(
        model=args.model,
        task=load_task(Path(args.task)),
        goal=args.goal,
        variants=parse_variants(args.variants),
        seeds=parse_seeds(args.seeds),
    )
    plan = build_plan(request)
    out = output_path(plan, Path(args.output_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError(f"refusing to overwrite existing plan: {out}")
    out.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote planned comparison: {out}")
    print("Status: planned_not_executed. No fine-tuning was started.")
    print("Next: review the plan, then use the generated arm definitions to create a preregistered execution workflow.")
    return 0


def cmd_execute(args: argparse.Namespace) -> int:
    destination, manifest = prepare_execution(
        Path(args.plan), Path(args.output_dir), reuse_prepared=args.confirm,
    )
    print(f"Prepared frozen configs and manifest: {destination}")
    print(f"Prepared {len(manifest['jobs'])} sequential training job(s).")
    print("Existing runs were checked; this execution will refuse to overwrite them.")
    if not args.confirm:
        print("No fine-tuning was started. Re-run with --confirm to begin the prepared jobs.")
        return 0
    print("Starting confirmed execution. Each job writes a distinct run directory under runs/.")
    return run_execution(manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surgerybench",
        description="Plan a fair architecture-surgery comparison without launching training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="write a non-overwriting example task configuration")
    init.add_argument("task", help="path for a new YAML task configuration")
    init.set_defaults(func=cmd_init)
    compare = sub.add_parser("compare", help="validate and write a comparison plan; does not train")
    compare.add_argument("--model", required=True, help="Hugging Face model ID recorded in the plan")
    compare.add_argument("--task", required=True, help="YAML task configuration created with `surgerybench init`")
    compare.add_argument("--goal", required=True, help='MVP supports e.g. "reduce latency by 25%"')
    compare.add_argument("--variants", default="baseline,drop,loop")
    compare.add_argument("--seeds", default="0,1,2")
    compare.add_argument("--output-dir", default="surgerybench-out")
    compare.set_defaults(func=cmd_compare)
    execute = sub.add_parser("execute", help="prepare a plan-derived execution; --confirm starts training")
    execute.add_argument("--plan", required=True, help="comparison-plan JSON produced by `surgerybench compare`")
    execute.add_argument("--output-dir", default="surgerybench-out",
                         help="directory containing immutable SurgeryBench execution records")
    execute.add_argument("--confirm", action="store_true",
                         help="start outcome-producing training after preparation and collision checks")
    execute.set_defaults(func=cmd_execute)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
