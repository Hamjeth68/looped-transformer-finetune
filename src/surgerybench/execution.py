"""Guarded execution preparation for SurgeryBench comparison plans.

This module creates immutable, plan-derived configs. It never overwrites a planned execution or
an existing research run. ``run_execution`` is deliberately separate so callers must opt into
outcome-producing work.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_plan(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"comparison plan does not exist: {path}")
    try:
        plan = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid comparison-plan JSON {path}: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("unsupported or malformed comparison plan")
    if plan.get("status") != "planned_not_executed":
        raise ValueError("only a planned_not_executed comparison plan may be executed")
    if not isinstance(plan.get("arms"), list) or not plan["arms"]:
        raise ValueError("comparison plan has no arms")
    return plan


def plan_id(plan: dict[str, Any]) -> str:
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()[:12]


def execution_dir(plan: dict[str, Any], output_dir: Path) -> Path:
    return output_dir / "executions" / plan_id(plan)


def arm_config(plan: dict[str, Any], arm: dict[str, Any], identifier: str) -> dict[str, Any]:
    training = arm["training"]
    return {
        "name": f"surgerybench_{identifier}_{arm['name']}",
        "model": plan["model"],
        "plan": arm["plan"],
        "steps": training["steps"],
        "lr": training["lr"],
        "seq_len": training["seq_len"],
        "batch_size": training["batch_size"],
        "eval_batch_size": training.get("eval_batch_size", 16),
        "weight_decay": training.get("weight_decay", 0.0),
        "warmup": training.get("warmup", 30),
        "grad_clip": training.get("grad_clip", 1.0),
        "eval_every": training.get("eval_every", 50),
        "val_blocks": training.get("val_blocks", 128),
        "sweep_loops": training.get("sweep_loops", [1, 2, 3, 4, 6]),
        "inject": False,
        "surgerybench": {
            "plan_id": identifier,
            "source": "surgerybench",
            "variant": arm["name"],
            "fairness_contract": arm["fairness_contract"],
        },
    }


def jobs_for(plan: dict[str, Any], config_dir: Path, identifier: str) -> list[dict[str, Any]]:
    jobs = []
    config_dir = config_dir.resolve()  # train.py runs with cwd=ROOT, so relative paths would break
    for arm in plan["arms"]:
        config = config_dir / f"{arm['name']}.yaml"
        name = f"surgerybench_{identifier}_{arm['name']}"
        for seed in arm["seeds"]:
            jobs.append({
                "variant": arm["name"],
                "seed": seed,
                "config": str(config),
                "expected_run_dir": str(ROOT / "runs" / f"{name}_s{seed}"),
                "command": [sys.executable, str(ROOT / "src" / "train.py"), "--config", str(config),
                            "--seed", str(seed)],
            })
    return jobs


def existing_runs(jobs: list[dict[str, Any]]) -> list[str]:
    return [job["expected_run_dir"] for job in jobs if Path(job["expected_run_dir"]).exists()]


def prepare_execution(plan_path: Path, output_dir: Path, *, reuse_prepared: bool = False) -> tuple[Path, dict[str, Any]]:
    """Materialize frozen configs and a manifest, refusing every overwrite/collision."""
    plan = load_plan(plan_path)
    identifier = plan_id(plan)
    destination = execution_dir(plan, output_dir)
    if destination.exists():
        if not reuse_prepared:
            raise ValueError(f"refusing to overwrite existing SurgeryBench execution: {destination}")
        manifest_path = destination / "execution-manifest.json"
        if not manifest_path.is_file() or (destination / "execution-log.jsonl").exists():
            raise ValueError(f"execution is not an untouched prepared manifest: {destination}")
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid prepared execution manifest: {manifest_path}") from exc
        if manifest.get("status") != "prepared_not_started" or manifest.get("plan_id") != identifier:
            raise ValueError(f"prepared manifest does not match plan: {destination}")
        # Another execution of the same plan may have produced these runs since this one was prepared.
        collisions = existing_runs(manifest.get("jobs", []))
        if collisions:
            raise ValueError("refusing to overwrite existing research run(s): " + ", ".join(collisions))
        return destination, manifest
    configs = destination / "configs"
    jobs = jobs_for(plan, configs, identifier)
    collisions = existing_runs(jobs)
    if collisions:
        raise ValueError("refusing to overwrite existing research run(s): " + ", ".join(collisions))

    configs.mkdir(parents=True)
    for arm in plan["arms"]:
        config_path = configs / f"{arm['name']}.yaml"
        config_path.write_text(yaml.safe_dump(arm_config(plan, arm, identifier), sort_keys=False))
    manifest = {
        "schema_version": 1,
        "status": "prepared_not_started",
        "plan_path": str(plan_path.resolve()),
        "plan_id": identifier,
        "execution_dir": str(destination.resolve()),
        "jobs": jobs,
        "safeguards": {
            "separate_configs": True,
            "existing_runs_checked": True,
            "overwrite_policy": "refuse",
            "network_note": "Training may access model or dataset caches, and may download public assets if absent.",
        },
    }
    (destination / "execution-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination, manifest


def run_execution(manifest: dict[str, Any]) -> int:
    """Run the prepared jobs sequentially, recording each outcome without masking failures."""
    execution = Path(manifest["execution_dir"])
    log_path = execution / "execution-log.jsonl"
    with log_path.open("x") as log:
        for job in manifest["jobs"]:
            record = {"variant": job["variant"], "seed": job["seed"], "command": job["command"]}
            if existing_runs([job]):
                # train.py reuses the directory and rewrites config.json and metrics.jsonl.
                record["refused"] = f"run directory already exists: {job['expected_run_dir']}"
                log.write(json.dumps(record) + "\n")
                return 1
            completed = subprocess.run(job["command"], cwd=ROOT, check=False)
            record["returncode"] = completed.returncode
            log.write(json.dumps(record) + "\n")
            log.flush()
            if completed.returncode != 0:
                return completed.returncode
    return 0
