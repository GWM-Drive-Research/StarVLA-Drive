import json
import os
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.navsim_official_preflight import (
    NavsimOfficialPreflightConfig,
    build_navsim_official_preflight,
    main,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def _make_navsim_layout(root: Path) -> None:
    _touch(root / "trainval_navsim_logs" / "trainval" / "log.pkl")
    _touch(root / "trainval_sensor_blobs" / "trainval" / "frame.jpg")
    _touch(root / "navhard_two_stage" / "sensor_blobs" / "frame.jpg")
    _touch(root / "navhard_two_stage" / "synthetic_scene_pickles" / "scene.pkl")


def _make_maps_root(root: Path) -> None:
    _touch(root / "nuplan-maps-v1.0" / "us-nv-las-vegas-strip.gpkg")


def _make_devkit(root: Path) -> None:
    _touch(root / "navsim" / "planning" / "script" / "run_pdm_score.py")
    _touch(root / "navsim" / "planning" / "script" / "run_metric_caching.py")


class NavsimOfficialPreflightTest(unittest.TestCase):
    def test_ready_preflight_installs_agent_and_builds_official_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "openscene"
            devkit_root = root / "navsim_devkit"
            metric_cache = root / "metric_cache"
            maps_root = root / "maps"
            eval_python = root / "navsim_eval_env" / "bin" / "python"
            _make_navsim_layout(dataset_root)
            _make_maps_root(maps_root)
            _make_devkit(devkit_root)
            _touch(eval_python)
            _touch(metric_cache / "metadata" / "metadata.csv")

            report = build_navsim_official_preflight(
                NavsimOfficialPreflightConfig(
                    dataset_root=dataset_root,
                    devkit_root=devkit_root,
                    package_root=root / "starvla",
                    metric_cache=metric_cache,
                    nuplan_maps_root=maps_root,
                    output_dir=root / "out",
                    eval_python=eval_python,
                    install_agent_config=True,
                    starvla_agent_config="examples/NAVSIM/train_files/pdm_style_smoke.yaml",
                ),
                installed_modules={"hydra", "omegaconf", "nuplan", "navsim", "pytorch_lightning"},
            )

        self.assertEqual(report["format"], "starvla_navsim_official_preflight_v1")
        self.assertEqual(report["status"], "ready")
        self.assertTrue(report["official_eval_ready"])
        self.assertTrue(report["installed_agent_config"].endswith("starvla_navsim_agent.yaml"))
        self.assertIn("agent=starvla_navsim_agent", report["command"])
        self.assertEqual(report["command"][0], str(eval_python))
        self.assertIn(f"metric_cache_path={metric_cache}", report["command"])
        self.assertIn("worker=sequential", report["command"])
        self.assertIn(f"synthetic_sensor_path={dataset_root / 'navhard_two_stage' / 'sensor_blobs'}", report["command"])
        self.assertEqual(report["metric_cache"]["status"], "ready")
        self.assertEqual(report["metric_cache"]["path"], str(metric_cache))
        self.assertEqual(report["environment"]["OPENSCENE_DATA_ROOT"], str(dataset_root))
        self.assertEqual(report["environment"]["PYTHONPATH"], os.pathsep.join((str(devkit_root), str(root / "starvla"))))
        self.assertEqual(
            report["runtime_environment"]["STARVLA_NAVSIM_AGENT_CONFIG"],
            "examples/NAVSIM/train_files/pdm_style_smoke.yaml",
        )
        self.assertEqual(report["python_dependencies"]["python_executable"], str(eval_python))

    def test_missing_metric_cache_blocks_official_claim_but_keeps_command_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "openscene"
            devkit_root = root / "navsim_devkit"
            maps_root = root / "maps"
            _make_navsim_layout(dataset_root)
            _make_maps_root(maps_root)
            _make_devkit(devkit_root)

            report = build_navsim_official_preflight(
                NavsimOfficialPreflightConfig(
                    dataset_root=dataset_root,
                    devkit_root=devkit_root,
                    metric_cache=root / "missing_metric_cache",
                    nuplan_maps_root=maps_root,
                    output_dir=root / "out",
                    metric_cache_max_workers=16,
                ),
                installed_modules={"hydra", "omegaconf", "nuplan", "pytorch_lightning"},
            )

        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["official_eval_ready"])
        self.assertIn("missing_metric_cache_metadata", report["issues"])
        self.assertIn("metric_cache_path=", " ".join(report["command"]))
        self.assertIn("run_navsim_metric_cache_command", report["next_actions"])
        self.assertEqual(report["metric_cache"]["status"], "build_command_ready")
        self.assertIn("run_metric_caching.py", report["metric_cache"]["command"][1])
        self.assertIn("train_test_split=navhard_two_stage", report["metric_cache"]["command"])
        self.assertIn(f"metric_cache_path={root / 'missing_metric_cache'}", report["metric_cache"]["command"])
        self.assertIn("worker=single_machine_thread_pool", report["metric_cache"]["command"])
        self.assertIn("force_feature_computation=false", report["metric_cache"]["command"])
        self.assertIn("worker.use_process_pool=true", report["metric_cache"]["command"])
        self.assertIn("worker.max_workers=16", report["metric_cache"]["command"])
        self.assertEqual(report["metric_cache"]["environment"]["OPENSCENE_DATA_ROOT"], str(dataset_root))
        self.assertEqual(report["metric_cache"]["environment"]["NUPLAN_MAPS_ROOT"], str(maps_root))
        self.assertEqual(report["metric_cache"]["environment"]["PYTHONPATH"], str(devkit_root))
        self.assertEqual(
            report["metric_cache"]["expected_metadata_dir"],
            str(root / "missing_metric_cache" / "metadata"),
        )

    def test_missing_maps_root_blocks_metric_cache_build_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "openscene"
            devkit_root = root / "navsim_devkit"
            _make_navsim_layout(dataset_root)
            _make_devkit(devkit_root)

            report = build_navsim_official_preflight(
                NavsimOfficialPreflightConfig(
                    dataset_root=dataset_root,
                    devkit_root=devkit_root,
                    metric_cache=root / "missing_metric_cache",
                    output_dir=root / "out",
                ),
                installed_modules={"hydra", "omegaconf"},
            )

        self.assertEqual(report["metric_cache"]["status"], "blocked")
        self.assertIn("missing_nuplan_maps_root", report["metric_cache"]["issues"])
        self.assertIn("missing_python_module:nuplan", report["issues"])
        self.assertIn("missing_python_module:pytorch_lightning", report["issues"])
        self.assertIn("set_nuplan_maps_root", report["next_actions"])
        self.assertIn("install_navsim_metric_dependencies", report["next_actions"])

    def test_missing_eval_python_blocks_official_command_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "openscene"
            devkit_root = root / "navsim_devkit"
            maps_root = root / "maps"
            _make_navsim_layout(dataset_root)
            _make_maps_root(maps_root)
            _make_devkit(devkit_root)

            report = build_navsim_official_preflight(
                NavsimOfficialPreflightConfig(
                    dataset_root=dataset_root,
                    devkit_root=devkit_root,
                    metric_cache=root / "missing_metric_cache",
                    nuplan_maps_root=maps_root,
                    output_dir=root / "out",
                    eval_python=root / "navsim_eval_env" / "bin" / "python",
                ),
            )

        self.assertEqual(report["command"][0], str(root / "navsim_eval_env" / "bin" / "python"))
        self.assertEqual(report["metric_cache"]["command"][0], str(root / "navsim_eval_env" / "bin" / "python"))
        self.assertIn("navsim_eval_python_not_found:", " ".join(report["issues"]))
        self.assertIn("create_navsim_python39_eval_env", report["next_actions"])

    def test_cli_writes_preflight_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "openscene"
            devkit_root = root / "navsim_devkit"
            output = root / "preflight.json"
            _make_navsim_layout(dataset_root)
            _make_devkit(devkit_root)

            exit_code = main(
                [
                    "--dataset-root",
                    str(dataset_root),
                    "--devkit-root",
                    str(devkit_root),
                    "--metric-cache",
                    str(root / "missing_metric_cache"),
                    "--nuplan-maps-root",
                    str(root / "maps"),
                    "--output-dir",
                    str(root / "out"),
                    "--output",
                    str(output),
                ]
            )
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["benchmark"], "navsim")
        self.assertEqual(payload["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
