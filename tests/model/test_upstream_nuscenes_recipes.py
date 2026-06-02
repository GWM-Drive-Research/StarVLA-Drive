import tempfile
import unittest
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE


class UpstreamNuscenesRecipeTest(unittest.TestCase):
    def test_colavla_recipe_required_paths_are_relative_and_public_safe(self) -> None:
        recipe_text = repr(COLAVLA_NUSCENES_RECIPE)

        self.assertEqual(COLAVLA_NUSCENES_RECIPE.algorithm, "colavla")
        self.assertEqual(COLAVLA_NUSCENES_RECIPE.framework_name, "ColaVLACompat")
        self.assertEqual(COLAVLA_NUSCENES_RECIPE.train_entrypoint, "tools/train.py")
        self.assertEqual(COLAVLA_NUSCENES_RECIPE.eval_entrypoint, "tools/test.py")
        self.assertEqual(COLAVLA_NUSCENES_RECIPE.metric_entrypoint, "evaluation/eval_planning_pkl.py")
        self.assertEqual(COLAVLA_NUSCENES_RECIPE.metric_keys, ("mean_l2", "l2_1s", "l2_2s", "l2_3s"))
        self.assertNotIn("/mnt/data", recipe_text)
        self.assertNotIn("/mnt/workspace", recipe_text)
        self.assertNotIn("private-user-home", recipe_text)
        for path in COLAVLA_NUSCENES_RECIPE.required_paths():
            self.assertFalse(path.is_absolute())

    def test_colavla_metric_parser_and_overfit_gates(self) -> None:
        text = "\n".join(
            [
                "Classification Accuracy: 1.0000 (1/1)",
                "mean_l2: 0.41340512369737165",
                "l2_1s: 0.4475040640078154",
                "l2_2s: 0.36829520747295874",
                "l2_3s: 0.4244160996113407",
            ]
        )

        metrics = COLAVLA_NUSCENES_RECIPE.parse_metric_text(text)
        self.assertLess(metrics["mean_l2"], 0.5)
        self.assertEqual(
            COLAVLA_NUSCENES_RECIPE.evaluate_metric_gates(metrics),
            {"mean_l2": True, "l2_3s": True},
        )

    def test_colavla_metric_gate_fails_bad_3s_l2(self) -> None:
        metrics = {
            "mean_l2": 3.2,
            "l2_1s": 0.9,
            "l2_2s": 2.3,
            "l2_3s": 9.02,
        }

        self.assertEqual(
            COLAVLA_NUSCENES_RECIPE.evaluate_metric_gates(metrics),
            {"mean_l2": False, "l2_3s": False},
        )

    def test_colavla_claim_boundaries_separate_train_overfit_and_eval(self) -> None:
        train = COLAVLA_NUSCENES_RECIPE.claim_boundary("train")
        overfit = COLAVLA_NUSCENES_RECIPE.claim_boundary("overfit")
        eval_text = COLAVLA_NUSCENES_RECIPE.claim_boundary("eval")
        released_eval = COLAVLA_NUSCENES_RECIPE.claim_boundary("released_checkpoint_eval")

        self.assertIn("not a paper metric claim", train)
        self.assertIn("diagnostic overfit gate", overfit)
        self.assertIn("performs no training", eval_text)
        self.assertIn("rejects released final ColaVLA checkpoints", eval_text)
        self.assertIn("evaluator and L2 metric protocol", released_eval)
        self.assertIn("not be reported as StarVLA training evidence", released_eval)

    def test_colavla_missing_paths_reports_minimal_checkout_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            present = root / COLAVLA_NUSCENES_RECIPE.upstream_root / COLAVLA_NUSCENES_RECIPE.train_entrypoint
            present.parent.mkdir(parents=True)
            present.write_text("# train\n", encoding="utf-8")

            missing = COLAVLA_NUSCENES_RECIPE.missing_paths(root)
            missing_text = "\n".join(str(path) for path in missing)

        self.assertNotIn("tools/train.py", missing_text)
        self.assertIn("tools/test.py", missing_text)
        self.assertIn("evaluation/eval_planning_pkl.py", missing_text)

    def test_local_colavla_checkout_has_declared_upstream_files(self) -> None:
        upstream_train = Path(COLAVLA_NUSCENES_RECIPE.upstream_root) / COLAVLA_NUSCENES_RECIPE.train_entrypoint
        if not upstream_train.exists():
            self.skipTest("third_party/colavla is not checked out")

        self.assertEqual(COLAVLA_NUSCENES_RECIPE.missing_paths("."), ())


if __name__ == "__main__":
    unittest.main()
