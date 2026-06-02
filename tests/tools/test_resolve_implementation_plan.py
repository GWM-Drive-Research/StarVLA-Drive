import json
import tempfile
import unittest
from pathlib import Path

from starVLA.roadmap_plan import REVIEW_DECISION_TEMPLATE_PATH
from starVLA.tools.resolve_implementation_plan import (
    build_default_locked_implementation_plan,
    build_implementation_plan,
    main,
)


class ResolveImplementationPlanTest(unittest.TestCase):
    def test_current_plan_is_executable_after_review_lock(self) -> None:
        plan = build_implementation_plan()

        self.assertTrue(plan["implementation_locked"])
        self.assertEqual(plan["next_action"], "start_locked_implementation")
        self.assertEqual(plan["active_gate_steps"][0]["step_id"], "G0-public-fixture-trainability")
        self.assertEqual(plan["active_gate_steps"][-1]["step_id"], "G4-bench2drive-route-conversion")
        self.assertEqual(plan["active_algorithm_steps"][0]["step_id"], "A0-navsim-baselines")
        self.assertEqual(plan["active_evidence_contracts"][0]["evidence_id"], "evidence:G0-public-fixture-trainability")

    def test_default_locked_plan_resolves_execution_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(_filled_decision_text(), encoding="utf-8")

            plan = build_implementation_plan(decision_path=decision_path)

        self.assertTrue(plan["implementation_locked"])
        self.assertEqual(
            [step["step_id"] for step in plan["active_gate_steps"]],
            [
                "G0-public-fixture-trainability",
                "G1-nuscenes-mini-raw-ppu",
                "G2-navsim-official-metric",
                "G3-waymo-e2e-shard-conversion",
                "G4-bench2drive-route-conversion",
            ],
        )
        self.assertEqual(
            [step["step_id"] for step in plan["backlog_gate_steps"]],
            ["G5-pandaset-py123d-one-scene", "G6-py123d-p2-batch-fixtures"],
        )
        self.assertEqual(
            [step["step_id"] for step in plan["active_algorithm_steps"]],
            [
                "A0-navsim-baselines",
                "A1-direct-vla-opendrive-autovla",
                "A2-waymo-diffusion-open-x-av",
                "A3-bench2drive-unidrive",
                "A4-last-vla-latent-reasoning",
                "A5-wma-world-token-family",
                "A6-reasoning-vla-alpamayo",
            ],
        )
        self.assertEqual(
            [step["step_id"] for step in plan["backlog_algorithm_steps"]],
            ["A7-emerging-2026-review-backlog"],
        )
        self.assertEqual(
            [step["step_id"] for step in plan["completed_algorithm_steps"]],
            ["A8-latest-open-vla-wma-expansion"],
        )
        self.assertEqual(
            [contract["source_step_id"] for contract in plan["active_evidence_contracts"]],
            [
                "G0-public-fixture-trainability",
                "G1-nuscenes-mini-raw-ppu",
                "G2-navsim-official-metric",
                "G3-waymo-e2e-shard-conversion",
                "G4-bench2drive-route-conversion",
                "A0-navsim-baselines",
                "A1-direct-vla-opendrive-autovla",
                "A2-waymo-diffusion-open-x-av",
                "A3-bench2drive-unidrive",
                "A4-last-vla-latent-reasoning",
                "A5-wma-world-token-family",
                "A6-reasoning-vla-alpamayo",
            ],
        )
        self.assertEqual(
            [contract["source_step_id"] for contract in plan["backlog_evidence_contracts"]],
            [
                "G5-pandaset-py123d-one-scene",
                "G6-py123d-p2-batch-fixtures",
                "A7-emerging-2026-review-backlog",
            ],
        )
        self.assertEqual(
            [contract["source_step_id"] for contract in plan["completed_evidence_contracts"]],
            ["A8-latest-open-vla-wma-expansion"],
        )

    def test_default_preview_does_not_require_current_lock_file(self) -> None:
        plan = build_default_locked_implementation_plan()

        self.assertTrue(plan["implementation_locked"])
        self.assertTrue(plan["review_ready"])
        self.assertEqual(plan["next_action"], "start_locked_implementation")
        self.assertEqual(
            [step["step_id"] for step in plan["active_gate_steps"][:3]],
            [
                "G0-public-fixture-trainability",
                "G1-nuscenes-mini-raw-ppu",
                "G2-navsim-official-metric",
            ],
        )
        self.assertEqual(plan["active_evidence_contracts"][0]["evidence_id"], "evidence:G0-public-fixture-trainability")
        self.assertEqual(
            plan["completed_algorithm_steps"][0]["step_id"],
            "A8-latest-open-vla-wma-expansion",
        )

    def test_alternative_lock_changes_gate_order(self) -> None:
        decision_text = _filled_decision_text()
        decision_text = _replace_last(
            decision_text,
            "official_metric_order = navsim_first",
            "official_metric_order = waymo_first",
        )
        decision_text = _replace_last(
            decision_text,
            "post_nuscenes_dwc_gate_order = waymo_first",
            "post_nuscenes_dwc_gate_order = bench2drive_first",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            decision_path = Path(tmp_dir) / "decisions.md"
            decision_path.write_text(decision_text, encoding="utf-8")

            plan = build_implementation_plan(decision_path=decision_path)

        self.assertEqual(
            [step["step_id"] for step in plan["active_gate_steps"][:5]],
            [
                "G0-public-fixture-trainability",
                "G1-nuscenes-mini-raw-ppu",
                "G3-waymo-e2e-shard-conversion",
                "G2-navsim-official-metric",
                "G4-bench2drive-route-conversion",
            ],
        )

    def test_resolver_cli_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "implementation_plan.json"

            exit_code = main(["--output", str(output_path)])

            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["implementation_locked"])
        self.assertEqual(payload["active_gate_steps"][0]["step_id"], "G0-public-fixture-trainability")
        self.assertEqual(
            payload["active_evidence_contracts"][0]["evidence_id"],
            "evidence:G0-public-fixture-trainability",
        )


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
