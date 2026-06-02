import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.navsim_eval import NavsimOfficialEvalConfig, build_navsim_official_command, run_navsim_official_eval


class NavsimOfficialEvalTest(unittest.TestCase):
    def test_missing_official_entrypoint_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = NavsimOfficialEvalConfig(
                devkit_root=Path(tmp_dir),
                agent_config="starvla_agent",
                output_dir=Path(tmp_dir) / "out",
            )

            with self.assertRaises(FileNotFoundError) as ctx:
                run_navsim_official_eval(config)

        self.assertIn("NAVSIM official evaluation entrypoint not found", str(ctx.exception))

    def test_builds_python_entrypoint_command_with_explicit_hydra_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            entrypoint = root / "navsim" / "planning" / "script" / "run_pdm_score.py"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("# official entrypoint\n", encoding="utf-8")
            config = NavsimOfficialEvalConfig(
                devkit_root=root,
                agent_config="starvla_agent",
                output_dir=root / "out",
                dataset_root=root / "openscene",
                metric_cache_path=root / "metric_cache",
                train_test_split="navhard_two_stage",
                experiment_name="starvla_smoke",
                extra_overrides=("agent.checkpoint=/tmp/checkpoint.pt",),
            )

            command = build_navsim_official_command(config)

        self.assertEqual(command[0], "python")
        self.assertEqual(command[1], str(entrypoint))
        self.assertIn("agent=starvla_agent", command)
        self.assertIn("train_test_split=navhard_two_stage", command)
        self.assertIn(f"metric_cache_path={root / 'metric_cache'}", command)
        self.assertIn(f"synthetic_sensor_path={root / 'openscene' / 'navhard_two_stage' / 'sensor_blobs'}", command)
        self.assertIn(
            f"synthetic_scenes_path={root / 'openscene' / 'navhard_two_stage' / 'synthetic_scene_pickles'}",
            command,
        )
        self.assertIn("agent.checkpoint=/tmp/checkpoint.pt", command)

    def test_builds_command_with_explicit_eval_python(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            entrypoint = root / "navsim" / "planning" / "script" / "run_pdm_score.py"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("# official entrypoint\n", encoding="utf-8")
            eval_python = root / "navsim_eval_env" / "bin" / "python"
            config = NavsimOfficialEvalConfig(
                devkit_root=root,
                agent_config="starvla_agent",
                output_dir=root / "out",
                python_executable=eval_python,
            )

            command = build_navsim_official_command(config)

        self.assertEqual(command[0], str(eval_python))
        self.assertEqual(command[1], str(entrypoint))

    def test_runs_official_entrypoint_and_parses_metrics_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            entrypoint = root / "navsim" / "planning" / "script" / "run_pdm_score.py"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("# official entrypoint\n", encoding="utf-8")
            metrics_path = root / "out" / "metrics.json"

            def fake_runner(*args, **kwargs):
                del kwargs
                metrics_path.parent.mkdir(parents=True)
                metrics_path.write_text(
                    json.dumps({"pdms": 91.3, "epdms": 86.8, "records": 2}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(args=args[0], returncode=0, stdout="ok\n", stderr="")

            config = NavsimOfficialEvalConfig(
                devkit_root=root,
                agent_config="starvla_agent",
                output_dir=root / "out",
                metrics_path=metrics_path,
                dataset_root=root / "openscene",
                metric_cache_path=root / "metric_cache",
                experiment_name="starvla_smoke",
                extra_overrides=("agent.checkpoint=/tmp/checkpoint.pt",),
            )

            result = run_navsim_official_eval(config, runner=fake_runner)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.metric_scope, "official_navsim")
        self.assertEqual(result.metrics["pdms"], 91.3)
        self.assertEqual(result.metrics["epdms"], 86.8)
        self.assertIn("agent=starvla_agent", result.command)
        self.assertIn("experiment_name=starvla_smoke", result.command)
        self.assertIn("agent.checkpoint=/tmp/checkpoint.pt", result.command)
        self.assertEqual(result.environment["OPENSCENE_DATA_ROOT"], str(root / "openscene"))
        self.assertEqual(result.environment["PYTHONPATH"].split(":")[0], str(root))

    def test_nonzero_official_command_fails_with_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            entrypoint = root / "navsim" / "planning" / "script" / "run_pdm_score.py"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("# official entrypoint\n", encoding="utf-8")

            def fake_runner(*args, **kwargs):
                del kwargs
                return subprocess.CompletedProcess(args=args[0], returncode=2, stdout="", stderr="hydra failed")

            config = NavsimOfficialEvalConfig(
                devkit_root=root,
                agent_config="starvla_agent",
                output_dir=root / "out",
            )

            with self.assertRaises(RuntimeError) as ctx:
                run_navsim_official_eval(config, runner=fake_runner)

        self.assertIn("hydra failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
