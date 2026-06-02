import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.audit_onevl_example import build_onevl_example_audit


def touch(root: Path, path: str, content: str = "") -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


class AuditOneVLExampleTest(unittest.TestCase):
    def test_reports_source_and_starvla_gates_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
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
                touch(root, path)

            trainability = root / "outputs" / "onevl_trainability.json"
            touch(
                root,
                "outputs/onevl_trainability.json",
                json.dumps({"format": "starvla_trainability_smoke_v1", "ok": True}),
            )
            checkpoint = root / "weights" / "model"
            image_root = root / "data" / "images"
            navsim_ref = root / "data" / "navsim_ref.json"
            train_jsonl = root / "data" / "train.jsonl"
            visual_decoder = root / "weights" / "visual_decoder"
            qwen = root / "weights" / "qwen"
            metric = root / "outputs" / "navsim_metric.json"
            for path in (checkpoint, image_root, visual_decoder, qwen):
                path.mkdir(parents=True)
            for path in (navsim_ref, train_jsonl):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
            metric.parent.mkdir(parents=True, exist_ok=True)
            metric.write_text(
                json.dumps(
                    {
                        "format": "starvla_onevl_navsim_metric_v1",
                        "starvla_promotable": True,
                        "artifact_origin": "starvla_official_run",
                        "metric_scope": "official_navsim",
                        "claim_scope": "official",
                        "pdms": 0.8884,
                    }
                ),
                encoding="utf-8",
            )

            audit = build_onevl_example_audit(
                repo_root=root,
                trainability_artifact=trainability.relative_to(root),
                env={
                    "STARVLA_ONEVL_MODEL_PATH": str(checkpoint),
                    "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                    "STARVLA_ONEVL_NAVSIM_REF_JSON": str(navsim_ref),
                    "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                    "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual_decoder),
                    "STARVLA_ONEVL_TRAIN_JSONL": str(train_jsonl),
                    "STARVLA_ONEVL_NAVSIM_METRIC_JSON": str(metric),
                },
            )

        self.assertEqual(audit["claim_boundary"], "official_metric_comparable")
        self.assertEqual(audit["blocked_gates"], [])
        gate_status = {gate["name"]: gate["status"] for gate in audit["gates"]}
        self.assertEqual(gate_status["upstream_source"], "passed")
        self.assertEqual(gate_status["starvla_migration_assets"], "passed")
        self.assertEqual(gate_status["released_checkpoint_parity_inputs"], "passed")


if __name__ == "__main__":
    unittest.main()
