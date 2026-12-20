"""Small checks for generated v3 release macros."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v3_release import result_macros


def test_result_macros_are_generated_from_analysis_values():
    row = {"delta": -0.0075, "ci_test": [-0.01, -0.005], "ci_tost": [-0.009, -0.006],
           "verdict": "A better", "ppl_ratio": 0.99}
    value = "\n".join(result_macros("vthreeExample", row))
    assert r"\vthreeExampleDelta" in value
    assert "-0.0075" in value and "-1.00\\%" in value
