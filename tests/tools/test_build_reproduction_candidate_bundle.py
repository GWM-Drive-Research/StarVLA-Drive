import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION
from starVLA.tools.build_reproduction_candidate_bundle import (
    FORMAT_VERSION,
    build_reproduction_candidate_bundle,
    main,
)


class BuildReproductionCandidateBundleTest(unittest.TestCase):
    def test_builds_verified_override_and_registry_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            inputs = _write_candidate_inputs(root)

            bundle = build_reproduction_candidate_bundle(
                framework="DrivingPDMPlanner",
                output_dir=root / "candidate",
                repo_root=root,
                upstream_revision="navsim-upstream-sha",
                recipe_doc=inputs["recipe_doc"],
                official_metric_artifact=inputs["official_metric"],
                license_note="NAVSIM license reviewed for candidate docs",
                config_mapping="configs/drivingpdmplanner.yaml",
                created_at="2026-05-25T00:00:00+00:00",
            )

            recipe = json.loads(Path(bundle["artifacts"]["training_recipe"]).read_text(encoding="utf-8"))
            validation = json.loads(Path(bundle["artifacts"]["override_validation_json"]).read_text(encoding="utf-8"))
            registry = json.loads(Path(bundle["artifacts"]["artifact_registry_json"]).read_text(encoding="utf-8"))

        self.assertEqual(bundle["format"], FORMAT_VERSION)
        self.assertEqual(recipe["status"], "verified")
        self.assertEqual(recipe["claim_level"], OFFICIAL_REPRODUCTION)
        self.assertEqual(validation["summary"]["ready_for_registry"], 1)
        self.assertEqual(registry["summary"]["verified"], 1)
        self.assertEqual(bundle["summary"]["ready_for_registry"], 1)

    def test_optional_strict_artifacts_promote_candidate_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            inputs = _write_candidate_inputs(root)
            strict = _write_strict_inputs(root)

            bundle = build_reproduction_candidate_bundle(
                framework="DrivingPDMPlanner",
                output_dir=root / "candidate",
                repo_root=root,
                upstream_revision="navsim-upstream-sha",
                recipe_doc=inputs["recipe_doc"],
                official_metric_artifact=inputs["official_metric"],
                license_note="NAVSIM license reviewed for candidate docs",
                config_mapping="configs/drivingpdmplanner.yaml",
                sota_readiness=strict["sota_readiness"],
                launch_environment=strict["launch_environment"],
                algorithm_promotion=strict["algorithm_promotion"],
                official_gates=strict["official_gates"],
                leaderboard=strict["leaderboard"],
                created_at="2026-05-25T00:00:00+00:00",
            )

            matrix = json.loads(Path(bundle["artifacts"]["sota_training_matrix_json"]).read_text(encoding="utf-8"))
            fidelity = json.loads(Path(bundle["artifacts"]["reproduction_fidelity_json"]).read_text(encoding="utf-8"))
            confirmation = json.loads(
                Path(bundle["artifacts"]["dwc_sota_suite_confirmation_json"]).read_text(encoding="utf-8")
            )

        self.assertEqual(matrix["summary"]["sota_training_ready"], 1)
        self.assertEqual(fidelity["summary"]["faithful_reproduction_ready"], 1)
        self.assertEqual(confirmation["summary"]["standard_sota_training_ready"], 1)
        self.assertEqual(bundle["summary"]["faithful_reproduction_ready"], 1)

    def test_cli_writes_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            inputs = _write_candidate_inputs(root)

            exit_code = main(
                [
                    "--framework",
                    "DrivingPDMPlanner",
                    "--output-dir",
                    str(root / "candidate"),
                    "--repo-root",
                    str(root),
                    "--upstream-revision",
                    "navsim-upstream-sha",
                    "--recipe-doc",
                    str(inputs["recipe_doc"]),
                    "--official-metric-artifact",
                    str(inputs["official_metric"]),
                    "--license-note",
                    "NAVSIM license reviewed for candidate docs",
                    "--config-mapping",
                    "configs/drivingpdmplanner.yaml",
                    "--created-at",
                    "2026-05-25T00:00:00+00:00",
                ]
            )
            summary = json.loads((root / "candidate" / "candidate_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(summary["summary"]["ready_for_registry"], 1)


def _write_candidate_inputs(root: Path) -> dict[str, Path]:
    (root / "configs").mkdir()
    (root / "docs").mkdir()
    (root / "metrics").mkdir()
    (root / "configs" / "drivingpdmplanner.yaml").write_text(
        "framework:\n  name: DrivingPDMPlanner\n",
        encoding="utf-8",
    )
    recipe_doc = root / "docs" / "drivingpdmplanner.md"
    recipe_doc.write_text("# DrivingPDMPlanner\n", encoding="utf-8")
    official_metric = root / "metrics" / "navsim.json"
    official_metric.write_text(
        json.dumps(
            {
                "format": "starvla_navsim_score_artifact_v1",
                "benchmark": "navsim",
                "claim_scope": "official",
                "metric_scope": "official_navsim",
                "pdms": 0.9,
                "records": 100,
            }
        ),
        encoding="utf-8",
    )
    return {"recipe_doc": recipe_doc, "official_metric": official_metric}


def _write_strict_inputs(root: Path) -> dict[str, Path]:
    paths = {
        "sota_readiness": root / "sota_readiness.json",
        "launch_environment": root / "launch_environment.json",
        "algorithm_promotion": root / "algorithm_promotion.json",
        "official_gates": root / "official_gates.json",
        "leaderboard": root / "leaderboard.json",
    }
    paths["sota_readiness"].write_text(
        json.dumps(
            {
                "format": "starvla_dwc_sota_readiness_v1",
                "framework_rows": [
                    {
                        "framework": "DrivingPDMPlanner",
                        "dataset": "NAVSIM/OpenScene",
                        "trainability_status": "real_trainable",
                        "comparison_status": "official_metric_comparable",
                        "sota_claim_status": "not_sota_smoke_or_compatibility",
                        "blockers": ["faithful_reproduction_not_claimed"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    paths["launch_environment"].write_text(
        json.dumps(
            {
                "format": "starvla_dwc_launch_environment_v1",
                "algorithm_rows": [{"framework": "DrivingPDMPlanner", "launch_status": "ready"}],
            }
        ),
        encoding="utf-8",
    )
    paths["algorithm_promotion"].write_text(
        json.dumps(
            {
                "format": "starvla_algorithm_promotion_plan_v1",
                "framework_rows": [
                    {
                        "framework": "DrivingPDMPlanner",
                        "promotion_status": "metric_ready_claim_level_pending_review",
                        "next_actions": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    paths["official_gates"].write_text(
        json.dumps(
            {
                "format": "starvla_official_benchmark_gates_v1",
                "summary": {"total": 1, "official_ready": 1, "official_pending": 0, "invalid_artifacts": 0},
                "gates": [
                    {
                        "dataset": "NAVSIM/OpenScene",
                        "benchmark": "navsim",
                        "status": "official_metric_ready",
                        "official_claim_ready": True,
                        "primary_metric_name": "pdms",
                        "primary_metric": 0.9,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    paths["leaderboard"].write_text(
        json.dumps([{"benchmark": "navsim", "status": "pass", "metric_scope": "official_navsim"}]),
        encoding="utf-8",
    )
    return paths


if __name__ == "__main__":
    unittest.main()
