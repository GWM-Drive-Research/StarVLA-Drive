import tempfile
import unittest
from pathlib import Path

from starVLA.roadmap_plan import (
    REVIEW_DECISION_TEMPLATE_PATH,
    recommended_decision_locks,
    review_decision_impacts,
    review_questions,
    review_scope_checklist,
)
from starVLA.tools.export_execution_runbook import DEFAULT_EXECUTION_RUNBOOK_PATH
from starVLA.tools.export_review_artifact_index import (
    DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH,
    DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH,
)
from starVLA.tools.export_review_brief import DEFAULT_REVIEW_BRIEF_PATH
from starVLA.tools.validate_review_plan import (
    DEFAULT_CURRENT_REVIEW_STATE_MD_PATH,
    DEFAULT_GOAL_READINESS_MD_PATH,
    validate_review_plan,
)


class ValidateReviewPlanTest(unittest.TestCase):
    def test_current_review_plan_has_no_issues(self) -> None:
        self.assertEqual(validate_review_plan(), [])

    def test_current_review_plan_documents_recommended_defaults(self) -> None:
        packet = Path("docs/starvla_drive_review_packet.md").read_text(encoding="utf-8")
        decisions = Path(REVIEW_DECISION_TEMPLATE_PATH).read_text(encoding="utf-8")

        for recommendation in recommended_decision_locks():
            with self.subTest(key=recommendation.key):
                expected = f"{recommendation.key} = {recommendation.recommended_value}"
                self.assertIn(expected, packet)
                self.assertIn(expected, decisions)
        for impact in review_decision_impacts():
            with self.subTest(impact=impact.key):
                self.assertIn(impact.key, packet)
                self.assertIn(impact.key, decisions)
                for value in (impact.recommended_value, *impact.alternatives):
                    self.assertIn(value, packet)
                    self.assertIn(value, decisions)
        for item in review_scope_checklist():
            with self.subTest(scope=item.key):
                self.assertIn(item.key, packet)
                self.assertIn(item.key, decisions)
                for required_ref in item.required_refs:
                    self.assertIn(required_ref, packet)
                    self.assertIn(required_ref, decisions)

    def test_detects_stale_review_packet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            packet_path = Path(tmp_dir) / "packet.md"
            packet_path.write_text("stale\n", encoding="utf-8")

            issues = validate_review_plan(packet_path=packet_path)

        self.assertTrue(any("not synced" in issue for issue in issues))

    def test_detects_stale_review_brief(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            brief_path = Path(tmp_dir) / "brief.md"
            brief_path.write_text("stale\n", encoding="utf-8")

            issues = validate_review_plan(brief_path=brief_path)

        self.assertTrue(any("review brief is not synced" in issue for issue in issues))

    def test_detects_stale_goal_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            goal_path = Path(tmp_dir) / "goal.md"
            goal_path.write_text("stale\n", encoding="utf-8")

            issues = validate_review_plan(goal_readiness_md_path=goal_path)

        self.assertTrue(any("goal readiness Markdown is not synced" in issue for issue in issues))

    def test_detects_readme_missing_review_brief_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            readme_path = Path(tmp_dir) / "README.md"
            readme_path.write_text(
                "Use docs/starvla_drive_review_packet.md for full review.\n",
                encoding="utf-8",
            )

            issues = validate_review_plan(readme_path=readme_path)

        self.assertTrue(any("README missing review brief entrypoint" in issue for issue in issues))

    def test_detects_decision_template_missing_review_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text("# Decisions\n", encoding="utf-8")

            issues = validate_review_plan(decision_path=decision_path)

        self.assertTrue(any("missing review question" in issue for issue in issues))
        self.assertTrue(any("Implementation Lock" in issue for issue in issues))

    def test_detects_master_plan_missing_generated_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            plan_path = Path(tmp_dir) / "review_plan.md"
            plan_path.write_text("Keep NAVSIM as the first official metric gate\n", encoding="utf-8")

            issues = validate_review_plan(master_plan_path=plan_path)

        self.assertTrue(any("review master plan missing generated source" in issue for issue in issues))

    def test_detects_master_plan_missing_review_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            plan_path = Path(tmp_dir) / "review_plan.md"
            plan_path.write_text(
                "\n".join(
                    (
                        "starVLA/dataset_plan.py",
                        "starVLA/dwc_gate_plan.py",
                        "starVLA/gate_execution_plan.py",
                        "starVLA/native_layout_plan.py",
                        "starVLA/reproduction_plan.py",
                        "starVLA/algorithm_coverage_plan.py",
                        "starVLA/algorithm_execution_plan.py",
                        "starVLA/roadmap_plan.py",
                        "starVLA/traceability_plan.py",
                        review_questions()[0],
                    )
                ),
                encoding="utf-8",
            )

            issues = validate_review_plan(master_plan_path=plan_path)

        self.assertTrue(any("review master plan missing review question" in issue for issue in issues))

    def test_detects_stale_review_question_count_phrasing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            packet_path = Path(tmp_dir) / "packet.md"
            packet_path.write_text("four review questions\n", encoding="utf-8")

            issues = validate_review_plan(packet_path=packet_path)

        self.assertTrue(any("stale review phrase" in issue for issue in issues))

    def test_require_lock_rejects_unfilled_decision_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(_minimal_decision_text(lock_value="TBD"), encoding="utf-8")

            issues = validate_review_plan(decision_path=decision_path, require_lock=True)

        self.assertTrue(any("review decision lock is not filled" in issue for issue in issues))

    def test_require_lock_rejects_unknown_decision_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(
                "\n".join(
                    (
                        "# Decisions",
                        "## Review Scope Checklist",
                        *(entry.key for entry in review_scope_checklist()),
                        *(
                            required_ref
                            for entry in review_scope_checklist()
                            for required_ref in entry.required_refs
                        ),
                        "evidence_contracts",
                        "starVLA/evidence_plan.py",
                        *review_questions(),
                        "## Decision Impact Summary",
                        *(entry.key for entry in review_decision_impacts()),
                        "## Allowed Review Lock Values",
                        *(
                            f"{entry.key}: {entry.recommended_value}, {', '.join(entry.alternatives)}"
                            for entry in review_decision_impacts()
                        ),
                        "## Recommended Defaults",
                        *(f"{entry.key} = {entry.recommended_value}" for entry in recommended_decision_locks()),
                        "## Implementation Lock",
                        "official_metric_order = waymo-frist",
                        "first_heavy_direct_vla_backbone = qwen",
                        "opendrivevla_autovla_scope = opendrive_first_auto_backlog",
                        "post_nuscenes_dwc_gate_order = waymo_first",
                        "emerging_2026_algorithm_scope = tracked_backlog",
                        "p2_py123d_scope = fixture_only",
                    )
                ),
                encoding="utf-8",
            )

            issues = validate_review_plan(decision_path=decision_path, require_lock=True)

        self.assertTrue(any("invalid review decision lock value" in issue for issue in issues))

    def test_require_lock_accepts_filled_decision_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(
                "\n".join(
                    (
                        "# Decisions",
                        "## Review Scope Checklist",
                        *(entry.key for entry in review_scope_checklist()),
                        *(
                            required_ref
                            for entry in review_scope_checklist()
                            for required_ref in entry.required_refs
                        ),
                        "evidence_contracts",
                        "starVLA/evidence_plan.py",
                        *review_questions(),
                        "## Decision Impact Summary",
                        *(entry.key for entry in review_decision_impacts()),
                        "## Allowed Review Lock Values",
                        *(
                            f"{entry.key}: {entry.recommended_value}, {', '.join(entry.alternatives)}"
                            for entry in review_decision_impacts()
                        ),
                        "## Recommended Defaults",
                        *(f"{entry.key} = {entry.recommended_value}" for entry in recommended_decision_locks()),
                        "## Implementation Lock",
                        "official_metric_order = navsim_first",
                        "first_heavy_direct_vla_backbone = qwen",
                        "opendrivevla_autovla_scope = opendrive_first_auto_backlog",
                        "post_nuscenes_dwc_gate_order = waymo_first",
                        "emerging_2026_algorithm_scope = tracked_backlog",
                        "p2_py123d_scope = fixture_only",
                    )
                ),
                encoding="utf-8",
            )

            issues = validate_review_plan(decision_path=decision_path, require_lock=True)

        self.assertEqual(issues, [])

    def test_uses_default_decision_template_path(self) -> None:
        self.assertTrue(Path(REVIEW_DECISION_TEMPLATE_PATH).exists())

    def test_side_docs_point_to_current_review_sources(self) -> None:
        readme = Path("README.md").read_text(encoding="utf-8")
        reproduction = Path("docs/reproduction_matrix.md").read_text(encoding="utf-8")
        dataset_adapters = Path("docs/dataset_adapters.md").read_text(encoding="utf-8")
        review_plan = Path("docs/starvla_drive_review_plan.md").read_text(encoding="utf-8")

        self.assertIn("docs/starvla_drive_review_acceptance_matrix.md", readme)
        self.assertIn("docs/starvla_drive_review_handoff.md", readme)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH, readme)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH, readme)
        self.assertIn(DEFAULT_REVIEW_BRIEF_PATH, readme)
        self.assertIn("docs/starvla_drive_review_checklist.md", readme)
        self.assertIn(str(DEFAULT_CURRENT_REVIEW_STATE_MD_PATH), readme)
        self.assertIn(str(DEFAULT_GOAL_READINESS_MD_PATH), readme)
        self.assertIn(DEFAULT_EXECUTION_RUNBOOK_PATH, readme)
        self.assertIn("docs/starvla_drive_review_packet.md", readme)
        self.assertIn("docs/starvla_drive_review_decisions.md", readme)
        self.assertIn("python3 -m starVLA.tools.review_status", readme)
        self.assertIn("python3 -m starVLA.tools.resolve_implementation_plan", readme)
        self.assertIn("starVLA/algorithm_coverage_plan.py", reproduction)
        self.assertIn("starVLA/algorithm_execution_plan.py", reproduction)
        self.assertIn("docs/starvla_drive_review_packet.md", reproduction)
        self.assertIn("starVLA/evidence_plan.py", review_plan)
        self.assertIn("docs/starvla_drive_review_acceptance_matrix.md", review_plan)
        self.assertIn("docs/starvla_drive_review_handoff.md", review_plan)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH, review_plan)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH, review_plan)
        self.assertIn("docs/starvla_drive_review_checklist.md", review_plan)
        self.assertIn(str(DEFAULT_GOAL_READINESS_MD_PATH), review_plan)
        self.assertIn(DEFAULT_EXECUTION_RUNBOOK_PATH, review_plan)
        self.assertIn("starVLA/dwc_gate_plan.py", dataset_adapters)
        self.assertIn("starVLA/gate_execution_plan.py", dataset_adapters)
        self.assertIn("python3 -m starVLA.tools.export_review_plan --format markdown", dataset_adapters)
        self.assertIn("starVLA/native_layout_plan.py", review_plan)
        self.assertIn(DEFAULT_REVIEW_BRIEF_PATH, review_plan)


def _minimal_decision_text(*, lock_value: str) -> str:
    return "\n".join(
        (
            "# Decisions",
            "## Review Scope Checklist",
            *(entry.key for entry in review_scope_checklist()),
            *(
                required_ref
                for entry in review_scope_checklist()
                for required_ref in entry.required_refs
            ),
            "evidence_contracts",
            "starVLA/evidence_plan.py",
            *review_questions(),
            "## Decision Impact Summary",
            *(entry.key for entry in review_decision_impacts()),
            "## Allowed Review Lock Values",
            *(
                f"{entry.key}: {entry.recommended_value}, {', '.join(entry.alternatives)}"
                for entry in review_decision_impacts()
            ),
            "## Recommended Defaults",
            *(f"{entry.key} = {entry.recommended_value}" for entry in recommended_decision_locks()),
            "## Implementation Lock",
            f"official_metric_order = {lock_value}",
            f"first_heavy_direct_vla_backbone = {lock_value}",
            f"opendrivevla_autovla_scope = {lock_value}",
            f"post_nuscenes_dwc_gate_order = {lock_value}",
            f"emerging_2026_algorithm_scope = {lock_value}",
            f"p2_py123d_scope = {lock_value}",
        )
    )


if __name__ == "__main__":
    unittest.main()
