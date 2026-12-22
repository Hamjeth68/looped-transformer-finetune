"""SurgeryBench planning tests: no model download or training required."""
from pathlib import Path

import pytest
import yaml

from surgerybench.cli import EXAMPLE_TASK, main
from surgerybench.execution import prepare_execution
from surgerybench.planning import ComparisonRequest, build_plan, parse_latency_goal, parse_seeds, parse_variants


def test_parse_contracts():
    assert parse_variants("baseline, drop,loop") == ("baseline", "drop", "loop")
    assert parse_seeds("0, 1,2") == (0, 1, 2)
    assert parse_latency_goal("reduce latency by 25%") == {"metric": "latency", "target_reduction": 0.25}
    with pytest.raises(ValueError):
        parse_variants("baseline,loop,loop")
    with pytest.raises(ValueError):
        parse_seeds("0,nope")
    with pytest.raises(ValueError):
        parse_latency_goal("make it fast")


def test_plan_has_fair_arms_and_no_execution_claim():
    plan = build_plan(ComparisonRequest(
        model="HuggingFaceTB/SmolLM2-135M", task=EXAMPLE_TASK,
        goal="reduce latency by 25%", variants=("baseline", "drop", "loop"), seeds=(0, 1, 2),
    ))
    assert plan["status"] == "planned_not_executed"
    assert [a["plan"] for a in plan["arms"]] == [
        "0-29", "0-17, 24-29", "0-11, (12-17)x2, 24-29",
    ]
    assert all(a["fairness_contract"]["same_seed_set"] for a in plan["arms"])


def test_cli_init_then_compare(tmp_path: Path):
    task = tmp_path / "task.yaml"
    assert main(["init", str(task)]) == 0
    assert yaml.safe_load(task.read_text()) == EXAMPLE_TASK
    assert main([
        "compare", "--model", "HuggingFaceTB/SmolLM2-135M", "--task", str(task),
        "--goal", "reduce latency by 25%", "--output-dir", str(tmp_path / "out"),
    ]) == 0
    plans = list((tmp_path / "out").glob("comparison-plan-*.json"))
    assert len(plans) == 1
    assert '"status": "planned_not_executed"' in plans[0].read_text()


def test_prepare_execution_writes_isolated_configs_without_training(tmp_path: Path, monkeypatch):
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump(EXAMPLE_TASK))
    assert main([
        "compare", "--model", "HuggingFaceTB/SmolLM2-135M", "--task", str(task),
        "--goal", "reduce latency by 25%", "--output-dir", str(tmp_path / "plans"),
    ]) == 0
    plan = next((tmp_path / "plans").glob("comparison-plan-*.json"))
    import surgerybench.execution as execution
    monkeypatch.setattr(execution, "ROOT", tmp_path / "repo")
    (tmp_path / "repo" / "runs").mkdir(parents=True)
    destination, manifest = prepare_execution(plan, tmp_path / "prepared")
    assert manifest["status"] == "prepared_not_started"
    assert len(manifest["jobs"]) == 9
    assert (destination / "configs" / "baseline.yaml").is_file()
    assert (destination / "execution-manifest.json").is_file()
    assert not (destination / "execution-log.jsonl").exists()
    reused_destination, reused_manifest = prepare_execution(plan, tmp_path / "prepared", reuse_prepared=True)
    assert reused_destination == destination
    assert reused_manifest == manifest


def _prepared_plan(tmp_path: Path, monkeypatch):
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump(EXAMPLE_TASK))
    assert main([
        "compare", "--model", "HuggingFaceTB/SmolLM2-135M", "--task", str(task),
        "--goal", "reduce latency by 25%", "--output-dir", str(tmp_path / "plans"),
    ]) == 0
    import surgerybench.execution as execution
    monkeypatch.setattr(execution, "ROOT", tmp_path / "repo")
    (tmp_path / "repo" / "runs").mkdir(parents=True)
    return next((tmp_path / "plans").glob("comparison-plan-*.json"))


def test_reused_manifest_refuses_runs_created_since_preparation(tmp_path: Path, monkeypatch):
    plan = _prepared_plan(tmp_path, monkeypatch)
    _, manifest = prepare_execution(plan, tmp_path / "prepared")
    Path(manifest["jobs"][0]["expected_run_dir"]).mkdir()  # e.g. another output dir ran the same plan
    with pytest.raises(ValueError, match="existing research run"):
        prepare_execution(plan, tmp_path / "prepared", reuse_prepared=True)


def test_run_execution_refuses_existing_run_dir_without_training(tmp_path: Path, monkeypatch):
    plan = _prepared_plan(tmp_path, monkeypatch)
    import surgerybench.execution as execution
    _, manifest = prepare_execution(plan, tmp_path / "prepared")
    Path(manifest["jobs"][0]["expected_run_dir"]).mkdir()
    monkeypatch.setattr(execution.subprocess, "run", lambda *a, **k: pytest.fail("training must not start"))
    assert execution.run_execution(manifest) == 1


def test_config_paths_are_absolute_for_relative_output_dir(tmp_path: Path, monkeypatch):
    plan = _prepared_plan(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    _, manifest = prepare_execution(plan, Path("relative-out"))
    for job in manifest["jobs"]:
        assert Path(job["config"]).is_absolute() and Path(job["config"]).is_file()
        assert job["command"][3] == job["config"]


def test_single_layer_loop_block_uses_parseable_range():
    from looped import parse_plan
    from surgerybench.planning import _plans
    plans = _plans(n_layers=6, drop_start=3, block_size=1)
    assert "(2-2)x2" in plans["loop"]
    parse_plan(plans["loop"], 6)
