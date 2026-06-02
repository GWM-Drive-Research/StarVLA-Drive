import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.navsim_eval_env_preflight import (
    NavsimEvalEnvPreflightConfig,
    build_navsim_eval_env_preflight,
    main,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def _make_devkit(root: Path) -> None:
    _touch(root / "requirements.txt")
    _touch(root / "environment.yml")
    _touch(root / "setup.py")
    _touch(root / "navsim" / "__init__.py")


class NavsimEvalEnvPreflightTest(unittest.TestCase):
    def test_ready_eval_env_reports_no_issues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "navsim_devkit"
            env_python = root / "env" / "bin" / "python"
            micromamba = root / "bin" / "micromamba"
            _make_devkit(devkit)
            _touch(env_python)
            _touch(micromamba)

            report = build_navsim_eval_env_preflight(
                NavsimEvalEnvPreflightConfig(
                    devkit_root=devkit,
                    env_python=env_python,
                    micromamba=micromamba,
                ),
                command_resolver=lambda name: None,
                version_probe=lambda _: "3.9.19",
                module_probe=lambda _python, _modules, _devkit: {
                    "hydra": True,
                    "omegaconf": True,
                    "nuplan": True,
                    "navsim": True,
                },
            )

        self.assertEqual(report["format"], "starvla_navsim_eval_env_preflight_v1")
        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["issues"], [])
        self.assertIn("install_requirements", report["commands"])
        self.assertIn("run_navsim_official_preflight_with_eval_python", report["next_actions"])

    def test_missing_env_reports_creator_and_install_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "navsim_devkit"
            micromamba = root / "micromamba"
            _make_devkit(devkit)
            _touch(micromamba)

            report = build_navsim_eval_env_preflight(
                NavsimEvalEnvPreflightConfig(
                    devkit_root=devkit,
                    env_root=root / "navsim-eval-env",
                    micromamba=micromamba,
                ),
                command_resolver=lambda name: None,
            )

        self.assertEqual(report["status"], "blocked")
        self.assertIn("navsim_eval_python_not_found:", " ".join(report["issues"]))
        self.assertIn("create_navsim_python39_eval_env", report["next_actions"])
        self.assertIn("create_env", report["commands"])
        self.assertIn("install_requirements", report["commands"])
        self.assertIn("python=3.9", report["commands"]["create_env"])

    def test_missing_micromamba_path_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "navsim_devkit"
            _make_devkit(devkit)

            report = build_navsim_eval_env_preflight(
                NavsimEvalEnvPreflightConfig(
                    devkit_root=devkit,
                    env_root=root / "navsim-eval-env",
                    micromamba=root / "missing" / "micromamba",
                ),
                command_resolver=lambda name: None,
            )

        self.assertIn("micromamba_not_found:", " ".join(report["issues"]))
        self.assertIn("provide_conda_mamba_or_micromamba_binary", report["next_actions"])

    def test_existing_wrong_python_reports_version_and_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "navsim_devkit"
            env_python = root / "env" / "bin" / "python"
            _make_devkit(devkit)
            _touch(env_python)

            report = build_navsim_eval_env_preflight(
                NavsimEvalEnvPreflightConfig(devkit_root=devkit, env_python=env_python),
                command_resolver=lambda name: None,
                version_probe=lambda _: "3.12.3",
                module_probe=lambda _python, _modules, _devkit: {
                    "hydra": True,
                    "omegaconf": True,
                    "nuplan": False,
                    "navsim": True,
                },
            )

        self.assertIn("navsim_eval_python_version_mismatch:3.12.3", report["issues"])
        self.assertIn("missing_python_module:nuplan", report["issues"])
        self.assertIn("install_navsim_requirements_into_eval_env", report["next_actions"])

    def test_cli_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "navsim_devkit"
            output = root / "report.json"
            _make_devkit(devkit)

            exit_code = main(
                [
                    "--devkit-root",
                    str(devkit),
                    "--env-root",
                    str(root / "navsim-eval-env"),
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
