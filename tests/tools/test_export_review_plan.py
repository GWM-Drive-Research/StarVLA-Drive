import json
import tempfile
import unittest
from pathlib import Path

from starVLA.algorithm_coverage_plan import ALGORITHM_COVERAGE_PLAN, algorithm_names
from starVLA.algorithm_execution_plan import (
    ALGORITHM_EXECUTION_QUEUE,
    covered_algorithm_names,
    covered_framework_names,
)
from starVLA.algorithm_execution_plan import (
    execution_step_ids as algorithm_execution_step_ids,
)
from starVLA.dwc_gate_plan import DWC_GATE_PLAN, gate_ids
from starVLA.gate_execution_plan import GATE_EXECUTION_QUEUE, execution_step_ids
from starVLA.native_layout_plan import NATIVE_LAYOUT_PLAN, layout_paths, layout_tree
from starVLA.reproduction_plan import framework_names
from starVLA.roadmap_plan import (
    REVIEW_DECISION_TEMPLATE_PATH,
    ROADMAP_PLAN,
    done_definition,
    phase_ids,
    recommended_decision_locks,
    review_decision_impacts,
    review_questions,
    review_scope_checklist,
)
from starVLA.tools.export_review_acceptance_matrix import (
    DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH,
    render_review_acceptance_matrix,
)
from starVLA.tools.export_review_acceptance_matrix import main as acceptance_matrix_main
from starVLA.tools.export_review_artifact_index import (
    DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH,
    DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH,
    build_review_artifact_index,
    render_review_artifact_index_json,
    render_review_artifact_index_markdown,
)
from starVLA.tools.export_review_artifact_index import main as artifact_index_main
from starVLA.tools.export_review_brief import DEFAULT_REVIEW_BRIEF_PATH, render_review_brief
from starVLA.tools.export_review_brief import main as brief_main
from starVLA.tools.export_review_handoff import DEFAULT_REVIEW_HANDOFF_PATH, render_review_handoff
from starVLA.tools.export_review_handoff import main as handoff_main
from starVLA.tools.export_review_master_plan import main as master_plan_main
from starVLA.tools.export_review_master_plan import render_review_master_plan
from starVLA.tools.export_review_plan import main, render_review_plan
from starVLA.traceability_plan import TRACEABILITY_PLAN, requirement_ids


class ExportReviewPlanTest(unittest.TestCase):
    def test_roadmap_contains_required_phase_order(self) -> None:
        self.assertEqual(
            phase_ids(),
            (
                "P0.0",
                "P0.1",
                "P0.2",
                "P0.3",
                "P1.0",
                "P1.1",
                "P1.2",
                "P1.3",
                "P2",
            ),
        )

    def test_every_phase_has_gate_and_exit_evidence(self) -> None:
        for phase in ROADMAP_PLAN:
            with self.subTest(phase=phase.phase_id):
                self.assertTrue(phase.purpose)
                self.assertTrue(phase.deliverables)
                self.assertTrue(phase.exit_evidence)
                self.assertTrue(phase.gate)
                self.assertTrue(phase.status)

    def test_navsim_official_gate_is_explicit(self) -> None:
        navsim_phase = next(phase for phase in ROADMAP_PLAN if phase.phase_id == "P0.3")

        self.assertIn("NAVSIM", navsim_phase.purpose)
        self.assertTrue(any("PDMS" in evidence for evidence in navsim_phase.exit_evidence))

    def test_dwc_gate_plan_covers_all_real_data_gates(self) -> None:
        self.assertEqual(
            gate_ids(),
            (
                "dwc-nuscenes-mini-raw",
                "dwc-navsim-official",
                "dwc-waymo-e2e-shard",
                "dwc-bench2drive-route",
                "dwc-pandaset-py123d",
                "dwc-p2-py123d-batch",
            ),
        )
        for gate in DWC_GATE_PLAN:
            with self.subTest(gate=gate.gate_id):
                self.assertTrue(gate.root_envs)
                self.assertTrue(gate.input_format)
                self.assertTrue(gate.conversion_plan)
                self.assertTrue(gate.pass_criteria)
                self.assertTrue(gate.next_actions)

    def test_gate_execution_queue_covers_trainability_gates_in_order(self) -> None:
        self.assertEqual(
            execution_step_ids(),
            (
                "G0-public-fixture-trainability",
                "G1-nuscenes-mini-raw-ppu",
                "G2-navsim-official-metric",
                "G3-waymo-e2e-shard-conversion",
                "G4-bench2drive-route-conversion",
                "G5-pandaset-py123d-one-scene",
                "G6-py123d-p2-batch-fixtures",
            ),
        )
        queue_gate_ids = {entry.gate_id for entry in GATE_EXECUTION_QUEUE}
        for gate_id in gate_ids():
            with self.subTest(gate_id=gate_id):
                self.assertIn(gate_id, queue_gate_ids)
        for step in GATE_EXECUTION_QUEUE:
            with self.subTest(step=step.step_id):
                self.assertTrue(step.command_template)
                self.assertTrue(step.expected_artifacts)
                self.assertTrue(step.done_check)
                self.assertTrue(step.status)

    def test_native_layout_expands_expected_review_paths(self) -> None:
        paths = set(layout_paths())

        for expected_path in (
            "starVLA/canonical/",
            "starVLA/adapters/",
            "starVLA/dataloader/manifest_dataset.py",
            "starVLA/model/framework/reproductions/",
            "starVLA/model/modules/scene_encoder.py",
            "starVLA/eval/",
            "starVLA/tools/",
            "deployment/",
            "examples/NAVSIM/",
            "examples/nuScenes/",
            "examples/WaymoE2E/",
            "examples/Bench2Drive/",
            "examples/Argoverse2/",
            "examples/nuPlan/",
            "examples/KITTI360/",
            "examples/PandaSet/",
        ):
            with self.subTest(path=expected_path):
                self.assertIn(expected_path, paths)
        for entry in NATIVE_LAYOUT_PLAN:
            with self.subTest(path=entry.path):
                self.assertTrue(entry.purpose)
                self.assertTrue(entry.review_status)
                self.assertNotIn("starVLA/domains", entry.path)
                self.assertNotIn("starVLA/driving", entry.path)
        tree = layout_tree()
        self.assertIn("starVLA/", tree)
        self.assertIn("canonical/", tree)
        self.assertIn("examples/", tree)
        self.assertIn("PandaSet/", tree)
        self.assertNotIn("PandaSet/  # planned", tree)
        self.assertNotIn("domains/", tree)
        self.assertNotIn("driving/", tree)

    def test_current_algorithm_coverage_audit_tracks_key_families(self) -> None:
        names = set(algorithm_names())
        for name in (
            "OpenDriveVLA",
            "AutoVLA",
            "UniDriveVLA",
            "LaST-VLA",
            "ChainFlow-VLA",
            "DriveWorld-VLA / CoWorld-VLA / VLA-World",
            "MindVLA-U1",
            "SAMoE-VLA",
            "AutoMoT",
            "LVDrive",
            "Reasoning-VLA / Alpamayo-style reasoning",
            "LatentVLA",
            "StyleVLA",
            "DriveFine",
            "ORION",
            "Senna",
            "WiseAD",
            "Drive-JEPA",
        ):
            self.assertIn(name, names)
        for entry in ALGORITHM_COVERAGE_PLAN:
            with self.subTest(algorithm=entry.algorithm):
                self.assertTrue(entry.primary_reference.startswith("https://"))
                self.assertTrue(entry.starvla_target)
                self.assertTrue(entry.implementation_gate)
                self.assertTrue(entry.review_decision)

    def test_algorithm_execution_queue_covers_frameworks_and_algorithm_audit(self) -> None:
        self.assertEqual(
            algorithm_execution_step_ids(),
            (
                "A0-navsim-baselines",
                "A1-direct-vla-opendrive-autovla",
                "A2-waymo-diffusion-open-x-av",
                "A3-bench2drive-unidrive",
                "A4-last-vla-latent-reasoning",
                "A5-wma-world-token-family",
                "A6-reasoning-vla-alpamayo",
                "A7-emerging-2026-review-backlog",
                "A8-latest-open-vla-wma-expansion",
            ),
        )
        queue_frameworks = set(covered_framework_names())
        for framework_name in framework_names():
            with self.subTest(framework_name=framework_name):
                self.assertIn(framework_name, queue_frameworks)
        queue_algorithms = set(covered_algorithm_names())
        for algorithm in algorithm_names():
            with self.subTest(algorithm=algorithm):
                self.assertIn(algorithm, queue_algorithms)
        for step in ALGORITHM_EXECUTION_QUEUE:
            with self.subTest(step=step.step_id):
                self.assertTrue(step.implementation_tasks)
                self.assertTrue(step.command_template)
                self.assertTrue(step.expected_artifacts)
                self.assertTrue(step.done_check)
                self.assertTrue(step.claim_boundary)

    def test_review_questions_and_done_definition_are_not_empty(self) -> None:
        self.assertGreaterEqual(len(review_questions()), 6)
        self.assertGreaterEqual(len(done_definition()), 5)

    def test_recommended_decision_locks_cover_all_review_keys(self) -> None:
        recommendations = recommended_decision_locks()

        self.assertEqual(
            tuple(entry.key for entry in recommendations),
            (
                "official_metric_order",
                "first_heavy_direct_vla_backbone",
                "opendrivevla_autovla_scope",
                "post_nuscenes_dwc_gate_order",
                "emerging_2026_algorithm_scope",
                "p2_py123d_scope",
            ),
        )
        for entry in recommendations:
            with self.subTest(key=entry.key):
                self.assertTrue(entry.recommended_value)
                self.assertTrue(entry.rationale)

    def test_review_decision_impacts_match_lock_keys(self) -> None:
        recommendations = recommended_decision_locks()
        impacts = review_decision_impacts()

        self.assertEqual(tuple(entry.key for entry in impacts), tuple(entry.key for entry in recommendations))
        for impact in impacts:
            with self.subTest(key=impact.key):
                self.assertIn(impact.question, review_questions())
                self.assertTrue(impact.recommended_value)
                self.assertTrue(impact.alternatives)
                self.assertTrue(impact.affected_gates)
                self.assertTrue(impact.affected_algorithm_steps)
                self.assertTrue(impact.implementation_effect)
                self.assertTrue(impact.change_cost)

    def test_review_scope_checklist_covers_review_artifacts(self) -> None:
        checklist = review_scope_checklist()

        self.assertEqual(
            tuple(item.key for item in checklist),
            (
                "native_folder_layout",
                "p0_p1_trainability",
                "dwc_ppu_real_data_gates",
                "key_algorithm_execution",
                "official_metric_boundaries",
                "open_source_hygiene",
            ),
        )
        for item in checklist:
            with self.subTest(key=item.key):
                self.assertTrue(item.label)
                self.assertTrue(item.required_refs)

    def test_traceability_covers_user_objective(self) -> None:
        self.assertEqual(
            set(requirement_ids()),
            {
                "native-autodrive-framework",
                "all-trainsets-trainable",
                "key-vla-algorithms",
                "unified-eval-comparison",
                "reviewable-planning",
                "dwc-ppu-validation",
                "open-source-hygiene",
            },
        )
        for entry in TRACEABILITY_PLAN:
            with self.subTest(requirement_id=entry.requirement_id):
                self.assertTrue(entry.user_requirement)
                self.assertTrue(entry.plan_coverage)
                self.assertTrue(entry.acceptance_evidence)
                self.assertTrue(entry.current_status)
                self.assertTrue(entry.next_evidence)

    def test_renders_json_review_packet(self) -> None:
        payload = json.loads(render_review_plan(output_format="json"))

        self.assertIn("datasets", payload)
        self.assertIn("native_layout", payload)
        self.assertIn("dwc_gates", payload)
        self.assertIn("gate_execution_queue", payload)
        self.assertIn("algorithms", payload)
        self.assertIn("algorithm_coverage", payload)
        self.assertIn("algorithm_execution_queue", payload)
        self.assertIn("evidence_contracts", payload)
        self.assertIn("official_benchmark_gates", payload)
        self.assertIn("external_vla_sources", payload)
        self.assertIn("roadmap", payload)
        self.assertIn("traceability", payload)
        self.assertIn("decision_template_path", payload)
        self.assertIn("review_questions", payload)
        self.assertIn("done_definition", payload)
        self.assertIn("recommended_decision_locks", payload)
        self.assertIn("review_decision_impacts", payload)
        self.assertIn("review_scope_checklist", payload)
        self.assertIn("review_evidence_bundle_artifacts", payload)
        self.assertIn("active_evidence_contracts", payload["recommended_implementation_queue_preview"])
        self.assertIn("backlog_evidence_contracts", payload["recommended_implementation_queue_preview"])
        self.assertEqual(payload["decision_template_path"], REVIEW_DECISION_TEMPLATE_PATH)
        self.assertEqual(payload["roadmap"][0]["phase_id"], "P0.0")
        self.assertEqual(payload["native_layout"][0]["path"], "starVLA/canonical/")
        self.assertEqual(payload["datasets"][0]["dataset"], "NAVSIM/OpenScene")
        self.assertEqual(payload["dwc_gates"][0]["gate_id"], "dwc-nuscenes-mini-raw")
        self.assertEqual(payload["gate_execution_queue"][0]["step_id"], "G0-public-fixture-trainability")
        self.assertEqual(payload["algorithms"][0]["framework_name"], "DrivingPDMPlanner")
        self.assertEqual(payload["algorithm_coverage"][0]["algorithm"], "OpenDriveVLA")
        self.assertEqual(payload["algorithm_execution_queue"][0]["step_id"], "A0-navsim-baselines")
        self.assertEqual(payload["evidence_contracts"][0]["evidence_id"], "evidence:G0-public-fixture-trainability")
        self.assertEqual(payload["official_benchmark_gates"][0]["benchmark"], "navsim")
        self.assertEqual(payload["external_vla_sources"][0]["name"], "UniDriveVLA")
        self.assertEqual(payload["traceability"][0]["requirement_id"], "native-autodrive-framework")
        self.assertEqual(payload["recommended_decision_locks"][0]["recommended_value"], "navsim_first")
        self.assertEqual(payload["review_decision_impacts"][0]["key"], "official_metric_order")
        self.assertEqual(payload["review_scope_checklist"][0]["key"], "native_folder_layout")
        artifact_names = {entry["artifact"] for entry in payload["review_evidence_bundle_artifacts"]}
        self.assertEqual(
            artifact_names,
            {
                "bundle.json",
                "trainability.json",
                "leaderboard.json",
                "official_benchmark_gates.json",
                "official_blockers.json",
                "official_remediation_plan.json",
                "sota_readiness.json",
                "algorithm_promotion_plan.json",
                "sota_training_matrix.json",
                "review_state.json",
                "goal_readiness.json",
                "algorithm_dataset_traceability.json",
                "external_vla_sources.json",
                "upstream_reproduction_readiness.json",
                "implementation_evidence_ledger.json",
            },
        )

    def test_renders_markdown_review_packet(self) -> None:
        payload = render_review_plan(output_format="markdown")

        self.assertIn("# StarVLA-Drive Review Packet", payload)
        self.assertIn("## Native Folder Layout", payload)
        self.assertIn("```text\nstarVLA/", payload)
        self.assertIn("## Dataset Trainability Matrix", payload)
        self.assertIn("## DWC Dataset Gate Matrix", payload)
        self.assertIn("## Gate Execution Queue", payload)
        self.assertIn("## Algorithm Reproduction Matrix", payload)
        self.assertIn("## Current Algorithm Coverage Audit", payload)
        self.assertIn("## Algorithm Execution Queue", payload)
        self.assertIn("## External VLA/WMA Source Audit", payload)
        self.assertIn("starVLA.tools.audit_upstream_reproduction_readiness", payload)
        self.assertIn("## Evidence Contract Matrix", payload)
        self.assertIn("## Official Benchmark Gate Matrix", payload)
        self.assertIn("## Review Evidence Bundle Artifact Catalog", payload)
        self.assertIn("## Roadmap Gates", payload)
        self.assertIn("## Requirement Traceability", payload)
        self.assertIn("## Review Decision Impact Matrix", payload)
        self.assertIn("## Review Scope Checklist", payload)
        self.assertIn("## Allowed Review Lock Values", payload)
        self.assertIn("## Recommended Implementation Queue Preview", payload)
        self.assertIn("## Recommended Decision Locks", payload)
        self.assertIn("## Review Checklist", payload)
        self.assertIn("official_metric_order", payload)
        self.assertIn("navsim_first", payload)
        self.assertIn("Confirm the six review questions", payload)
        self.assertIn("native_folder_layout", payload)
        self.assertIn("parallel_if_capacity_allows", payload)
        self.assertIn("G0-public-fixture-trainability", payload)
        self.assertIn("A0-navsim-baselines", payload)
        self.assertIn("evidence:G0-public-fixture-trainability", payload)
        self.assertIn("official_artifact_missing", payload)
        self.assertIn("Active evidence contracts:", payload)
        self.assertIn("validate_review_plan --require-lock", payload)
        self.assertIn("## Review Decision Template", payload)
        self.assertIn("## Validation Command", payload)
        self.assertIn("python3 -m starVLA.tools.audit_drive_goal_readiness", payload)
        self.assertIn("--review-state outputs/review_evidence/review_state.json", payload)
        self.assertIn(
            "--implementation-ledger outputs/review_evidence/implementation_evidence_ledger.json",
            payload,
        )
        self.assertIn("python3 -m starVLA.tools.build_review_evidence_bundle", payload)
        self.assertIn("outputs/review_evidence", payload)
        self.assertIn("python3 -m starVLA.tools.validate_review_plan", payload)
        self.assertIn("official_blockers.json", payload)
        self.assertIn("official_remediation_plan.json", payload)
        self.assertIn("sota_readiness.json", payload)
        self.assertIn("algorithm_promotion_plan.json", payload)
        self.assertIn("review_state.json", payload)
        self.assertIn("goal_readiness.json", payload)
        self.assertIn("upstream_reproduction_readiness.json", payload)
        self.assertIn("NAVSIM/OpenScene", payload)
        self.assertIn("starVLA/canonical/", payload)
        self.assertIn("DrivingPDMPlanner", payload)
        self.assertIn("UniDriveVLA", payload)
        self.assertIn("UniWorldVLA", payload)
        self.assertIn("SimLingo", payload)
        self.assertIn("XPENG VLA 2.0 / X-World", payload)

    def test_rejects_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            render_review_plan(output_format="yaml")

    def test_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "review_packet.md"

            exit_code = main(["--format", "markdown", "--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            expected = render_review_plan(output_format="markdown") + "\n"
            self.assertEqual(output_path.read_text(encoding="utf-8"), expected)

    def test_static_review_packet_is_synced_with_export(self) -> None:
        packet_path = Path("docs/starvla_drive_review_packet.md")

        self.assertTrue(packet_path.exists())
        self.assertEqual(packet_path.read_text(encoding="utf-8"), render_review_plan(output_format="markdown") + "\n")

    def test_review_brief_is_synced_with_export(self) -> None:
        brief_path = Path(DEFAULT_REVIEW_BRIEF_PATH)

        self.assertTrue(brief_path.exists())
        self.assertEqual(brief_path.read_text(encoding="utf-8"), render_review_brief() + "\n")

    def test_review_brief_contains_lock_and_boundaries(self) -> None:
        brief = render_review_brief()

        self.assertIn("# StarVLA-Drive Review Brief", brief)
        self.assertIn(
            "Passed real-data tiny gates: dwc-nuscenes-mini-raw, dwc-navsim-official, dwc-waymo-e2e-shard, "
            "dwc-bench2drive-route, dwc-pandaset-py123d, dwc-p2-py123d-batch.",
            brief,
        )
        self.assertIn("Native layout entries planned:", brief)
        self.assertIn("Evidence contracts planned:", brief)
        self.assertIn("Probed real-data gates awaiting conversion: none.", brief)
        self.assertIn("official_metric_order = navsim_first", brief)
        self.assertIn("What Is Not Claimed Yet", brief)
        self.assertIn("Decision Impact Summary", brief)
        self.assertIn("Recommended Queue Preview", brief)
        self.assertIn("G0-public-fixture-trainability", brief)
        self.assertIn("A0-navsim-baselines", brief)
        self.assertIn("Completed algorithm steps outside the active queue", brief)
        self.assertIn("A8-latest-open-vla-wma-expansion", brief)
        self.assertIn("OpenTau, DriveFine, and DriveDreamer-Policy are cloned", brief)
        self.assertIn(
            "SimScale, RAD-2, DVGT-2, LightVLA, and StateTransformer-2 with 52 passing CPU/PPU rows",
            brief,
        )
        self.assertIn("52 passing CPU/PPU rows", brief)
        self.assertIn("81/82 planned frameworks pass real DWC CPU/PPU", brief)
        self.assertIn("Fresh framework-level DWC/PPU trainability rows still required:", brief)
        self.assertIn("`R3DPACompat`", brief)
        self.assertNotIn("`GenesisWorldModelCompat`, `DGGTCompat`", brief)
        self.assertNotIn("`DeepSightCompat`, `DriveMyWayCompat`, `R3DPACompat`", brief)
        self.assertIn("GenieDrive, Genesis, DGGT, GSDrive", brief)
        self.assertIn("SparseOccVLA, ResWorld, VectorWorld, WorldDrive, SNG-VLA, ELF-VLA, and VECTOR-Drive", brief)
        self.assertNotIn("55/61", brief)
        self.assertNotIn("48/61", brief)
        self.assertNotIn("48/54", brief)
        self.assertNotIn("54/54", brief)
        self.assertIn("Active evidence contracts:", brief)
        self.assertIn("Completed evidence contracts outside the active queue", brief)
        self.assertIn("python3 -m starVLA.tools.audit_drive_goal_readiness", brief)
        self.assertIn("--review-state <review_state.json>", brief)
        self.assertIn("--implementation-ledger <implementation_ledger.json>", brief)
        self.assertIn("python3 -m starVLA.tools.review_status", brief)
        self.assertIn("python3 -m starVLA.tools.resolve_implementation_plan", brief)
        self.assertIn("python3 -m starVLA.tools.audit_algorithm_dataset_traceability", brief)
        self.assertIn("python3 -m starVLA.tools.build_review_evidence_bundle", brief)
        self.assertIn("python3 -m starVLA.tools.implementation_evidence_ledger", brief)
        self.assertIn("python3 -m starVLA.tools.export_review_state", brief)
        self.assertIn("validate_review_plan --require-lock", brief)

    def test_review_brief_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "brief.md"

            exit_code = brief_main(["--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), render_review_brief() + "\n")

    def test_review_master_plan_mentions_generated_sources_and_questions(self) -> None:
        plan_path = Path("docs/starvla_drive_review_plan.md")
        plan = plan_path.read_text(encoding="utf-8")

        for source in (
            "starVLA/dataset_plan.py",
            "starVLA/dwc_gate_plan.py",
            "starVLA/gate_execution_plan.py",
            "starVLA/native_layout_plan.py",
            "starVLA/reproduction_plan.py",
            "starVLA/algorithm_coverage_plan.py",
            "starVLA/algorithm_execution_plan.py",
            "starVLA/evidence_plan.py",
            "starVLA/roadmap_plan.py",
            "starVLA/traceability_plan.py",
        ):
            with self.subTest(source=source):
                self.assertIn(source, plan)
        for question in review_questions():
            with self.subTest(question=question):
                self.assertIn(question, plan)
        self.assertIn(DEFAULT_REVIEW_BRIEF_PATH, plan)
        self.assertIn(DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH, plan)
        self.assertIn(DEFAULT_REVIEW_HANDOFF_PATH, plan)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH, plan)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH, plan)
        self.assertIn("docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md", plan)
        self.assertIn("python3 -m starVLA.tools.audit_drive_goal_readiness", plan)
        self.assertIn("Current Evidence Snapshot", plan)
        self.assertIn("DWC real trainability", plan)
        self.assertIn("Faithful reproduction", plan)
        self.assertIn("Evidence Levels", plan)
        self.assertIn("public_fixture_trainable", plan)
        self.assertIn("faithful_reproduction_ready", plan)
        self.assertIn("sota_claim_ready", plan)
        self.assertIn("UniWorldVLACompat", plan)
        self.assertIn("SimLingoCompat", plan)
        self.assertIn("DriveDreamer-Policy", plan)

    def test_review_master_plan_is_synced_with_export(self) -> None:
        plan_path = Path("docs/starvla_drive_review_plan.md")

        self.assertTrue(plan_path.exists())
        self.assertEqual(plan_path.read_text(encoding="utf-8"), render_review_master_plan() + "\n")

    def test_review_master_plan_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "review_master_plan.md"

            exit_code = master_plan_main(["--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), render_review_master_plan() + "\n")

    def test_review_handoff_is_synced_with_export(self) -> None:
        handoff_path = Path(DEFAULT_REVIEW_HANDOFF_PATH)

        self.assertTrue(handoff_path.exists())
        self.assertEqual(handoff_path.read_text(encoding="utf-8"), render_review_handoff() + "\n")

    def test_review_handoff_contains_decision_and_non_claim_boundaries(self) -> None:
        handoff = render_review_handoff()

        self.assertIn("# StarVLA-Drive Review Handoff", handoff)
        self.assertIn("official_metric_order = navsim_first", handoff)
        self.assertIn("first_heavy_direct_vla_backbone = qwen", handoff)
        self.assertIn("81/82", handoff)
        self.assertIn("Fresh framework-level DWC/PPU rows still required:", handoff)
        self.assertIn("`R3DPACompat`", handoff)
        self.assertNotIn("`GenesisWorldModelCompat`, `DGGTCompat`", handoff)
        self.assertNotIn("`DeepSightCompat`, `DriveMyWayCompat`, `R3DPACompat`", handoff)
        self.assertIn("DriveDreamer-Policy", handoff)
        self.assertIn("source-only repos source-only", handoff)
        self.assertIn("A finite training loss is not an official metric or SOTA claim", handoff)
        self.assertIn("python3 -m starVLA.tools.validate_review_plan --require-lock", handoff)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH, handoff)
        self.assertIn(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH, handoff)
        self.assertIn("docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md", handoff)

    def test_review_handoff_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "review_handoff.md"

            exit_code = handoff_main(["--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), render_review_handoff() + "\n")

    def test_review_artifact_index_is_synced_with_export(self) -> None:
        json_path = Path(DEFAULT_REVIEW_ARTIFACT_INDEX_JSON_PATH)
        md_path = Path(DEFAULT_REVIEW_ARTIFACT_INDEX_MD_PATH)

        self.assertTrue(json_path.exists())
        self.assertTrue(md_path.exists())
        self.assertEqual(json_path.read_text(encoding="utf-8"), render_review_artifact_index_json() + "\n")
        self.assertEqual(md_path.read_text(encoding="utf-8"), render_review_artifact_index_markdown() + "\n")

    def test_review_artifact_index_covers_review_state_and_boundaries(self) -> None:
        payload = build_review_artifact_index()
        markdown = render_review_artifact_index_markdown()

        self.assertTrue(payload["review_status"]["review_ready"])
        self.assertTrue(payload["review_status"]["implementation_locked"])
        self.assertEqual(payload["review_status"]["next_action"], "start_locked_implementation")
        self.assertEqual(payload["counts"]["dwc_real_trainable_frameworks"], 81)
        self.assertEqual(payload["counts"]["dwc_real_trainable_total"], 82)
        self.assertEqual(payload["counts"]["faithful_sota_claims"], 0)
        self.assertIn("DWC real trainability: `81/82`", markdown)
        self.assertIn("R3DPACompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertNotIn("GenesisWorldModelCompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertNotIn("DGGTCompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertNotIn("DrivePICompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertNotIn("GenieDriveCompat needs a fresh DWC/PPU real-data trainability row", markdown)
        self.assertIn("Waymo RFS/export artifact", markdown)
        self.assertIn("Bench2Drive CARLA closed-loop score", markdown)
        self.assertIn("DriveDreamer-Policy", markdown)
        self.assertIn("Cloning a repo into third_party is not faithful reproduction", markdown)
        self.assertIn("docs/starvla_drive_review_checklist.md", markdown)
        self.assertIn("starVLA.tools.export_review_checklist", markdown)
        self.assertIn("docs/third_party_vla_source_freshness.md", markdown)
        self.assertIn("--check-remote", markdown)
        self.assertIn("starVLA.tools.run_latest_public_source_dwc_gate", markdown)
        self.assertIn("latest_public_source_dwc_gate.json", markdown)
        self.assertIn("--nuplan-manifest \"$STARVLA_DWC_NUPLAN_MANIFEST\"", markdown)
        self.assertIn("--nuplan-root \"$STARVLA_DWC_NUPLAN_ROOT\"", markdown)
        self.assertIn("starVLA.tools.resolve_dwc_launch_environment", markdown)
        self.assertIn("dwc_launch_environment.json", markdown)
        self.assertIn("dwc_launch_environment.sh", markdown)
        self.assertIn("docs/dwc_known_candidate_structure_probe.md", markdown)
        self.assertIn("starVLA.tools.probe_dwc_known_candidate_roots", markdown)
        self.assertIn("docs/dwc_known_candidate_structure_probe.json", markdown)
        self.assertIn("docs/p2_dataset_remediation_plan.md", markdown)
        self.assertIn("starVLA.tools.export_p2_dataset_remediation_plan", markdown)
        self.assertIn("--kitti360-root \"$STARVLA_DWC_KITTI360_ROOT\"", markdown)
        self.assertNotIn("--kitti360-root \"$STARVLA_DWC_KITTI360_WINDOW_ROOT\"", markdown)
        self.assertIn("docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md", markdown)
        self.assertIn("docs/starvla_drive_plan_completeness.md", markdown)
        self.assertIn("starVLA.tools.audit_review_plan_completeness", markdown)
        self.assertIn("newest public-source framework rows", markdown)
        self.assertNotIn("newest ten public-source framework rows", markdown)
        self.assertNotIn("newest eight public-source framework rows", markdown)
        self.assertNotIn("newest six public-source framework rows", markdown)
        self.assertIn("starVLA.tools.export_current_review_state", markdown)
        self.assertIn("docs/starvla_drive_current_review_state.md", markdown)
        self.assertIn("python3 -m starVLA.tools.validate_review_plan --require-lock", markdown)
        self.assertIn(DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH, markdown)
        self.assertIn(DEFAULT_REVIEW_HANDOFF_PATH, markdown)

    def test_review_artifact_index_cli_writes_output_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "artifact_index.json"
            md_path = Path(tmp_dir) / "artifact_index.md"

            exit_code = artifact_index_main(["--output-json", str(json_path), "--output-md", str(md_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(json_path.read_text(encoding="utf-8"), render_review_artifact_index_json() + "\n")
            self.assertEqual(md_path.read_text(encoding="utf-8"), render_review_artifact_index_markdown() + "\n")

    def test_review_acceptance_matrix_is_synced_with_export(self) -> None:
        matrix_path = Path(DEFAULT_REVIEW_ACCEPTANCE_MATRIX_PATH)

        self.assertTrue(matrix_path.exists())
        self.assertEqual(matrix_path.read_text(encoding="utf-8"), render_review_acceptance_matrix() + "\n")

    def test_review_acceptance_matrix_covers_objective_and_boundaries(self) -> None:
        matrix = render_review_acceptance_matrix()

        self.assertIn("# StarVLA-Drive Review Acceptance Matrix", matrix)
        for requirement_id in requirement_ids():
            with self.subTest(requirement_id=requirement_id):
                self.assertIn(requirement_id, matrix)
        self.assertIn("ready_for_review", matrix)
        self.assertIn("approve_with_blockers_visible", matrix)
        self.assertIn("all-trainsets-trainable", matrix)
        self.assertIn("key-vla-algorithms", matrix)
        self.assertIn("unified-eval-comparison", matrix)
        self.assertIn("Hard Non-Claims", matrix)
        self.assertIn("not complete until every planned dataset", matrix)
        self.assertIn("not a faithful reproduction claim", matrix)

    def test_review_acceptance_matrix_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "acceptance_matrix.md"

            exit_code = acceptance_matrix_main(["--output", str(output_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(output_path.read_text(encoding="utf-8"), render_review_acceptance_matrix() + "\n")

    def test_review_decision_template_covers_questions(self) -> None:
        template_path = Path(REVIEW_DECISION_TEMPLATE_PATH)
        template = template_path.read_text(encoding="utf-8")

        for question in review_questions():
            with self.subTest(question=question):
                self.assertIn(question, template)
        self.assertIn("Approved Defaults", template)
        self.assertIn("Recommended Defaults", template)
        self.assertIn("Review Scope Checklist", template)
        self.assertIn("native_folder_layout", template)
        self.assertIn("evidence_contracts", template)
        self.assertIn("starVLA/evidence_plan.py", template)
        self.assertIn("starVLA/native_layout_plan.py", template)
        self.assertIn("Allowed Review Lock Values", template)
        self.assertIn("parallel_if_capacity_allows", template)
        self.assertIn("python3 -m starVLA.tools.review_status", template)
        self.assertIn("python3 -m starVLA.tools.resolve_implementation_plan", template)
        self.assertIn("Decision Impact Summary", template)
        self.assertIn("official_metric_order = navsim_first", template)
        self.assertIn("Reviewer Notes", template)
        self.assertIn("validate_review_plan --require-lock", template)


if __name__ == "__main__":
    unittest.main()
