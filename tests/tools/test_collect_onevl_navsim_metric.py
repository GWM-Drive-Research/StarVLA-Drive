import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.collect_onevl_navsim_metric import (
    FORMAT_VERSION,
    collect_onevl_navsim_metric,
    main,
    parse_navsim_score_txt,
)
from starVLA.tools.audit_onevl_example import build_onevl_example_audit


SCORE_CSV = """token,valid,cur_id,score
a,true,scene_a,0.5
b,true,scene_b,1.0
average,false,,0.75
"""


def write_required_audit_files(root: Path) -> None:
    for path in (
        "third_party/onevl/infer_onevl.py",
        "third_party/onevl/output/navsim/convert_to_eval.py",
        "third_party/onevl_training/swift/model/models/latent_cot.py",
        "third_party/onevl_training/swift/template/templates/qwen.py",
        "third_party/onevl_training/swift/loss/latent_cot.py",
        "docs/reproductions/onevlcompat.md",
        "docs/reproductions/onevlcompat.recipe.json",
        "examples/NAVSIM/train_files/onevl_compat_smoke.yaml",
        "starVLA/model/modules/onevl.py",
        "starVLA/model/modules/onevl_upstream.py",
        "starVLA/tools/build_onevl_navsim_manifest.py",
        "starVLA/tools/onevl_upstream_inference.py",
        "starVLA/tools/onevl_training_recipe.py",
        "starVLA/tools/submit_onevl_dlc.py",
        "starVLA/tools/collect_onevl_navsim_metric.py",
        "starVLA/tools/collect_onevl_reproduction_evidence.py",
        "starVLA/tools/audit_onevl_checkpoint.py",
        "starVLA/tools/onevl_reproduction_runner.py",
        "starVLA/tools/resolve_onevl_assets.py",
        "starVLA/tools/onevl_navsim_submission.py",
        "starVLA/tools/onevl_navsim_parallel_score.py",
        "starVLA/model/framework/reproductions/driving_algorithm_zoo.py",
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")


class CollectOneVLNavsimMetricTest(unittest.TestCase):
    def test_parses_upstream_score_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "navsim_results_eval.txt"
            path.write_text("run/path\n0.8884219545751539\n12145_1\n", encoding="utf-8")

            parsed = parse_navsim_score_txt(path)

        self.assertEqual(parsed["run_path"], "run/path")
        self.assertAlmostEqual(parsed["pdms"], 0.8884219545751539)
        self.assertEqual(parsed["valid_records"], 12145)
        self.assertEqual(parsed["metric_index"], 1)

    def test_collects_reference_metric_without_starvla_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "navsim_results_eval.csv"
            txt_path = root / "navsim_results_eval.txt"
            predictions_path = root / "navsim_results.json"
            eval_json_path = root / "navsim_results_eval.json"
            csv_path.write_text(SCORE_CSV, encoding="utf-8")
            txt_path.write_text("upstream/run\n0.75\n2_1\n", encoding="utf-8")
            predictions_path.write_text(json.dumps([{"output_text": "x"}, {"output_text": "y"}]), encoding="utf-8")
            eval_json_path.write_text(json.dumps({"predictions": [1, 2]}), encoding="utf-8")

            payload = collect_onevl_navsim_metric(
                score_csv=csv_path,
                score_txt=txt_path,
                predictions_json=predictions_path,
                eval_json=eval_json_path,
                artifact_origin="upstream_bundled_sample",
                min_valid_records=2,
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["metric_scope"], "onevl_upstream_reference_navsim")
        self.assertEqual(payload["claim_scope"], "reference")
        self.assertFalse(payload["starvla_promotable"])
        self.assertEqual(payload["claim_boundary"], "upstream_metric_reference")
        self.assertAlmostEqual(payload["pdms"], 0.75)
        self.assertAlmostEqual(payload["metric_delta_vs_txt"], 0.0)
        self.assertEqual(payload["prediction_records"], 2)
        self.assertEqual(payload["eval_prediction_records"], 2)

    def test_collects_starvla_official_metric_as_promotable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "navsim_results_eval.csv"
            output_path = root / "onevl_navsim_metric.json"
            csv_path.write_text(SCORE_CSV, encoding="utf-8")

            exit_code = main(
                [
                    str(csv_path),
                    "--artifact-origin",
                    "starvla_official_run",
                    "--min-valid-records",
                    "2",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["metric_scope"], "official_navsim")
        self.assertEqual(payload["claim_scope"], "official")
        self.assertTrue(payload["starvla_promotable"])
        self.assertEqual(payload["claim_boundary"], "official_metric_comparable")
        self.assertAlmostEqual(payload["pdms"], 0.75)

    def test_collects_parallel_official_function_metric_as_promotable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "navsim_results_eval.csv"
            csv_path.write_text(SCORE_CSV, encoding="utf-8")

            payload = collect_onevl_navsim_metric(
                score_csv=csv_path,
                artifact_origin="starvla_parallel_official_navsim_functions",
                min_valid_records=2,
            )

        self.assertEqual(payload["metric_scope"], "official_navsim")
        self.assertEqual(payload["claim_scope"], "official")
        self.assertTrue(payload["starvla_promotable"])
        self.assertEqual(payload["claim_boundary"], "official_metric_comparable")
        self.assertEqual(payload["pdms_source"], "average")

    def test_audit_keeps_upstream_reference_metric_below_official_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            write_required_audit_files(root)
            trainability = root / "outputs" / "onevl_trainability.json"
            trainability.parent.mkdir(parents=True)
            trainability.write_text(
                json.dumps({"format": "starvla_trainability_smoke_v1", "ok": True}),
                encoding="utf-8",
            )
            metric = collect_onevl_navsim_metric(
                score_csv=_write_text(root / "scores.csv", SCORE_CSV),
                artifact_origin="upstream_bundled_sample",
                min_valid_records=2,
            )
            metric_path = root / "outputs" / "onevl_reference_metric.json"
            metric_path.parent.mkdir(parents=True, exist_ok=True)
            metric_path.write_text(json.dumps(metric), encoding="utf-8")

            audit = build_onevl_example_audit(
                repo_root=root,
                trainability_artifact=trainability.relative_to(root),
                env={"STARVLA_ONEVL_NAVSIM_METRIC_JSON": str(metric_path)},
            )
            gate_status = {gate["name"]: gate["status"] for gate in audit["gates"]}

        self.assertEqual(gate_status["official_navsim_metric"], "reference_only")
        self.assertEqual(audit["claim_boundary"], "public_fixture_smoke")


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
