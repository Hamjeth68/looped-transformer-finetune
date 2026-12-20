"""Pure planning logic for SurgeryBench; intentionally does not execute training."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


SUPPORTED_VARIANTS = ("baseline", "drop", "loop")


@dataclass(frozen=True)
class ComparisonRequest:
    model: str
    task: dict[str, Any]
    goal: str
    variants: tuple[str, ...]
    seeds: tuple[int, ...]


def parse_variants(raw: str) -> tuple[str, ...]:
    variants = tuple(v.strip().lower() for v in raw.split(",") if v.strip())
    if not variants:
        raise ValueError("at least one variant is required")
    unknown = sorted(set(variants) - set(SUPPORTED_VARIANTS))
    if unknown:
        raise ValueError(f"unsupported variants: {', '.join(unknown)}; supported: {', '.join(SUPPORTED_VARIANTS)}")
    if len(set(variants)) != len(variants):
        raise ValueError("variants must not repeat")
    return variants


def parse_seeds(raw: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(s.strip()) for s in raw.split(",") if s.strip())
    except ValueError as exc:
        raise ValueError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise ValueError("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not repeat")
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be non-negative")
    return seeds


def parse_latency_goal(goal: str) -> dict[str, Any]:
    """Recognize the narrow MVP goal contract without pretending to optimize arbitrary prose."""
    match = re.fullmatch(r"\s*reduce\s+latency\s+by\s+(\d+(?:\.\d+)?)%\s*", goal, flags=re.I)
    if not match:
        raise ValueError('MVP supports goals like "reduce latency by 25%"')
    reduction = float(match.group(1)) / 100
    if not 0 < reduction < 1:
        raise ValueError("latency reduction must be greater than 0% and less than 100%")
    return {"metric": "latency", "target_reduction": reduction}


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Validate the deliberately small, evidence-first task contract for the MVP."""
    required = {"dataset", "num_layers", "drop_start", "block_size", "training"}
    missing = sorted(required - set(task))
    if missing:
        raise ValueError(f"task config missing required keys: {', '.join(missing)}")
    if task["dataset"] != "wikitext-2-raw-v1":
        raise ValueError("MVP currently supports only dataset: wikitext-2-raw-v1")
    for key in ("num_layers", "drop_start", "block_size"):
        if not isinstance(task[key], int):
            raise ValueError(f"task.{key} must be an integer")
    n, start, width = task["num_layers"], task["drop_start"], task["block_size"]
    if n < 3 or width < 1 or not width <= start or start + width > n:
        raise ValueError("task layer geometry must leave a full loop block before the dropped block")
    training = task["training"]
    if not isinstance(training, dict):
        raise ValueError("task.training must be a mapping")
    for key in ("steps", "lr", "seq_len", "batch_size"):
        if key not in training:
            raise ValueError(f"task.training missing required key: {key}")
    if not isinstance(training["steps"], int) or training["steps"] < 1:
        raise ValueError("task.training.steps must be a positive integer")
    if not isinstance(training["lr"], (int, float)) or training["lr"] <= 0:
        raise ValueError("task.training.lr must be positive")
    return task


def _span(lo: int, hi: int) -> str:
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _plans(n_layers: int, drop_start: int, block_size: int) -> dict[str, str]:
    before_loop = drop_start - block_size
    coda = drop_start + block_size
    baseline = _span(0, n_layers - 1)
    drop_parts = [_span(0, drop_start - 1)]
    if coda < n_layers:
        drop_parts.append(_span(coda, n_layers - 1))
    loop_parts: list[str] = []
    if before_loop > 0:
        loop_parts.append(_span(0, before_loop - 1))
    loop_parts.append(f"({before_loop}-{drop_start - 1})x2")  # looped.parse_plan needs (lo-hi)xN
    if coda < n_layers:
        loop_parts.append(_span(coda, n_layers - 1))
    return {"baseline": baseline, "drop": ", ".join(drop_parts), "loop": ", ".join(loop_parts)}


def build_plan(request: ComparisonRequest) -> dict[str, Any]:
    task = validate_task(request.task)
    goal = parse_latency_goal(request.goal)
    plans = _plans(task["num_layers"], task["drop_start"], task["block_size"])
    arms = []
    for variant in request.variants:
        plan = plans[variant]
        arms.append({
            "name": variant,
            "plan": plan,
            "seeds": list(request.seeds),
            "training": task["training"],
            "fairness_contract": {
                "same_base_model": True,
                "same_dataset_and_split": True,
                "same_seed_set": True,
                "same_training_budget": True,
                "comparison_role": "unmodified control" if variant == "baseline" else (
                    "layer-removal control" if variant == "drop" else "recurrent-depth intervention"),
            },
        })
    return {
        "schema_version": 1,
        "status": "planned_not_executed",
        "model": request.model,
        "task": task,
        "goal": {"text": request.goal, **goal},
        "variants": list(request.variants),
        "seeds": list(request.seeds),
        "arms": arms,
        "reporting_contract": {
            "primary_comparison": "loop versus drop, paired by seed",
            "required_metrics": ["task_loss", "latency", "parameter_count", "training_wall_time"],
            "uncertainty": "report seed-level values and paired confidence intervals before a recommendation",
            "prohibited_claim": "A plan alone does not demonstrate a latency reduction or quality preservation.",
        },
    }
