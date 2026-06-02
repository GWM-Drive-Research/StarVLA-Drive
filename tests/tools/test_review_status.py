import json
import tempfile
import unittest
from pathlib import Path

from starVLA.roadmap_plan import REVIEW_DECISION_TEMPLATE_PATH
from starVLA.tools.review_status import build_review_status, main


class ReviewStatusTest(unittest.TestCase):
    def test_current_review_status_is_ready_and_locked(self) -> None:
        status = build_review_status()

        self.assertTrue(status["review_ready"])
        self.assertTrue(status["implementation_locked"])
        self.assertEqual(status["issues"], [])
        self.assertEqual(status["missing_lock_keys"], [])
        self.assertEqual(status["unfilled_lock_keys"], [])
        self.assertEqual(status["invalid_lock_values"], {})
        self.assertEqual(status["next_action"], "start_locked_implementation")

    def test_review_status_accepts_filled_decision_template(self) -> None:
        decision_text = _filled_decision_text()

        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(decision_text, encoding="utf-8")

            status = build_review_status(decision_path=decision_path)

        self.assertTrue(status["review_ready"])
        self.assertTrue(status["implementation_locked"])
        self.assertEqual(status["unfilled_lock_keys"], [])
        self.assertEqual(status["invalid_lock_values"], {})
        self.assertEqual(status["next_action"], "start_locked_implementation")

    def test_review_status_reports_invalid_lock_values(self) -> None:
        decision_text = _replace_last(
            _filled_decision_text(),
            "official_metric_order = navsim_first",
            "official_metric_order = waymo-frist",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(decision_text, encoding="utf-8")

            status = build_review_status(decision_path=decision_path)

        self.assertFalse(status["implementation_locked"])
        self.assertEqual(status["invalid_lock_values"], {"official_metric_order": "waymo-frist"})
        self.assertEqual(status["next_action"], "fix_implementation_lock")

    def test_review_status_cli_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "review_status.json"

            exit_code = main(["--output", str(output_path)])

            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["review_ready"])
        self.assertTrue(payload["implementation_locked"])


def _filled_decision_text() -> str:
    decision_text = Path(REVIEW_DECISION_TEMPLATE_PATH).read_text(encoding="utf-8")
    replacements = {
        "official_metric_order = TBD": "official_metric_order = navsim_first",
        "first_heavy_direct_vla_backbone = TBD": "first_heavy_direct_vla_backbone = qwen",
        "opendrivevla_autovla_scope = TBD": "opendrivevla_autovla_scope = opendrive_first_auto_backlog",
        "post_nuscenes_dwc_gate_order = TBD": "post_nuscenes_dwc_gate_order = waymo_first",
        "emerging_2026_algorithm_scope = TBD": "emerging_2026_algorithm_scope = tracked_backlog",
        "p2_py123d_scope = TBD": "p2_py123d_scope = fixture_only",
    }
    for old, new in replacements.items():
        decision_text = decision_text.replace(old, new)
    return decision_text


def _replace_last(text: str, old: str, new: str) -> str:
    index = text.rfind(old)
    if index == -1:
        raise AssertionError(f"missing text to replace: {old}")
    return text[:index] + new + text[index + len(old) :]


if __name__ == "__main__":
    unittest.main()
