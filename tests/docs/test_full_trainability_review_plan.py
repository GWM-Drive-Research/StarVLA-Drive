import unittest
from pathlib import Path

PLAN_PATH = Path("docs/superpowers/plans/2026-05-26-starvla-drive-full-trainability-and-algorithms.md")


class FullTrainabilityReviewPlanTest(unittest.TestCase):
    def test_review_plan_exists_and_covers_objective_boundaries(self) -> None:
        plan = PLAN_PATH.read_text(encoding="utf-8")

        self.assertIn("# StarVLA-Drive Full Trainability And Algorithm Implementation Plan", plan)
        self.assertIn("Goal:", plan)
        self.assertIn("CanonicalDrivingWindow + manifest", plan)
        self.assertIn("81/82 framework rows", plan)
        self.assertIn("DWC trajectory-action ready datasets", plan)
        self.assertIn("AV2", plan)
        self.assertIn("KITTI-360", plan)
        self.assertIn("Waymo RFS", plan)
        self.assertIn("Bench2Drive CARLA", plan)
        self.assertIn("faithful SOTA reproduction", plan)

    def test_review_plan_names_required_source_of_truth_files(self) -> None:
        plan = PLAN_PATH.read_text(encoding="utf-8")

        for source_path in (
            "starVLA/dataset_plan.py",
            "starVLA/reproduction_plan.py",
            "starVLA/algorithm_execution_plan.py",
            "starVLA/gate_execution_plan.py",
            "starVLA/evidence_plan.py",
            "docs/starvla_drive_training_launch_matrix.md",
            "docs/starvla_drive_current_review_state.md",
        ):
            with self.subTest(source_path=source_path):
                self.assertIn(source_path, plan)

    def test_review_plan_has_executable_review_tasks(self) -> None:
        plan = PLAN_PATH.read_text(encoding="utf-8")

        for task_title in (
            "Task 1: Freeze Review Scope And Claim Boundaries",
            "Task 2: Make Every Dataset Gate Explicit",
            "Task 3: Promote Key VLA/WMA Algorithms By Evidence Level",
            "Task 4: Finish Unified Horizontal Evaluation",
            "Task 5: Turn Compatibility Rows Into Faithful Reproductions",
            "Task 6: Final Review Gate",
        ):
            with self.subTest(task_title=task_title):
                self.assertIn(f"### {task_title}", plan)

        self.assertIn("python3 -m starVLA.tools.validate_review_plan --require-lock", plan)
        self.assertIn("KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover tests", plan)


if __name__ == "__main__":
    unittest.main()
