import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_review_plan_completeness import (
    DEFAULT_PLAN_COMPLETENESS_JSON_PATH,
    DEFAULT_PLAN_COMPLETENESS_MD_PATH,
    build_review_plan_completeness,
    main,
    render_review_plan_completeness_json,
    render_review_plan_completeness_markdown,
)


class AuditReviewPlanCompletenessTest(unittest.TestCase):
    def test_payload_marks_planning_ready_without_claiming_execution_complete(self) -> None:
        payload = build_review_plan_completeness()

        self.assertEqual(payload["format"], "starvla_drive_review_plan_completeness_v1")
        self.assertEqual(payload["status"], "review_ready")
        self.assertEqual(payload["counts"]["planned_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["counts"]["planned_frameworks"], 82)
        self.assertEqual(payload["counts"]["ready_algorithm_rows"], 82)
        self.assertEqual(payload["counts"]["dwc_real_trainable_frameworks"], 81)
        self.assertEqual(payload["counts"]["dwc_real_trainable_total"], 82)
        self.assertEqual(payload["counts"]["dwc_trajectory_ready_datasets"], 6)
        self.assertEqual(payload["counts"]["dwc_trajectory_blocked_datasets"], 2)
        self.assertEqual(payload["counts"]["faithful_sota_claims"], 0)
        self.assertTrue(payload["non_claims"])

    def test_payload_covers_required_planning_axes(self) -> None:
        payload = build_review_plan_completeness()
        criteria_by_id = {criterion["id"]: criterion for criterion in payload["criteria"]}

        for criterion_id in (
            "review_entrypoints",
            "dataset_gate_plan",
            "algorithm_execution_plan",
            "unified_eval_plan",
            "claim_boundary",
            "verification_commands",
        ):
            with self.subTest(criterion_id=criterion_id):
                self.assertIn(criterion_id, criteria_by_id)
                self.assertEqual(criteria_by_id[criterion_id]["status"], "pass")
                self.assertTrue(criteria_by_id[criterion_id]["evidence"])

    def test_markdown_is_reviewer_facing_and_explicit_about_blockers(self) -> None:
        markdown = render_review_plan_completeness_markdown()

        self.assertIn("# StarVLA-Drive Review Plan Completeness", markdown)
        self.assertIn("Status: `review_ready`", markdown)
        self.assertIn("dataset_gate_plan", markdown)
        self.assertIn("algorithm_execution_plan", markdown)
        self.assertIn("unified_eval_plan", markdown)
        self.assertIn("Waymo RFS/export artifact", markdown)
        self.assertIn("Bench2Drive CARLA closed-loop score", markdown)
        self.assertIn("not an implementation-complete claim", markdown)

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "plan_completeness.json"
            md_path = Path(tmp_dir) / "plan_completeness.md"

            exit_code = main(["--output-json", str(json_path), "--output-md", str(md_path)])
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "review_ready")
        self.assertIn("Review Criteria", markdown)

    def test_static_plan_completeness_docs_are_synced(self) -> None:
        self.assertEqual(
            Path(DEFAULT_PLAN_COMPLETENESS_JSON_PATH).read_text(encoding="utf-8"),
            render_review_plan_completeness_json() + "\n",
        )
        self.assertEqual(
            Path(DEFAULT_PLAN_COMPLETENESS_MD_PATH).read_text(encoding="utf-8"),
            render_review_plan_completeness_markdown() + "\n",
        )


if __name__ == "__main__":
    unittest.main()
