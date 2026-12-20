"""Small checks for generated v3 release macros."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v3_release import make_zenodo_metadata, result_macros


def test_result_macros_are_generated_from_analysis_values():
    row = {"delta": -0.0075, "ci_test": [-0.01, -0.005], "ci_tost": [-0.009, -0.006],
           "verdict": "A better", "ppl_ratio": 0.99}
    value = "\n".join(result_macros("vthreeExample", row))
    assert r"\vthreeExampleDelta" in value
    assert "-0.0075" in value and "-1.00\\%" in value


def test_zenodo_metadata_includes_publisher_required_for_doi():
    rows = [{"a": "v3_loop_best", "b": b, "outcome": "test_block_losses.json",
             "delta": d, "ci_test": [d - 0.001, d + 0.001]}
            for b, d in (("v3_drop_best", 0.0022), ("v3_drop_best_x125", -0.0076))]
    meta = make_zenodo_metadata(rows)["metadata"]
    assert meta["publisher"] == "Zenodo"
    assert meta["publication_type"] == "preprint"
