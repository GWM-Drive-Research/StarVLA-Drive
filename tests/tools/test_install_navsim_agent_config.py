import tempfile
import unittest
from pathlib import Path

from starVLA.tools.install_navsim_agent_config import (
    NAVSIM_AGENT_CONFIG_RELATIVE_DIR,
    install_navsim_agent_config,
    main,
)


class InstallNavsimAgentConfigTest(unittest.TestCase):
    def test_installs_public_agent_config_into_devkit_hydra_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            destination = install_navsim_agent_config(
                devkit_root=root,
                source_config="examples/NAVSIM/eval_files/starvla_navsim_agent.yaml",
                agent_name="starvla_navsim_agent",
            )
            text = destination.read_text(encoding="utf-8")

        self.assertEqual(destination.name, "starvla_navsim_agent.yaml")
        self.assertTrue(str(destination).endswith(f"{NAVSIM_AGENT_CONFIG_RELATIVE_DIR}/starvla_navsim_agent.yaml"))
        self.assertIn("starVLA.eval.navsim_agent.StarVLANAVSIMAgent", text)

    def test_refuses_to_overwrite_existing_config_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            destination = root / NAVSIM_AGENT_CONFIG_RELATIVE_DIR / "starvla_navsim_agent.yaml"
            destination.parent.mkdir(parents=True)
            destination.write_text("existing: true\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                install_navsim_agent_config(
                    devkit_root=root,
                    source_config="examples/NAVSIM/eval_files/starvla_navsim_agent.yaml",
                )

    def test_cli_installs_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code = main(
                [
                    "--devkit-root",
                    tmp_dir,
                    "--source-config",
                    "examples/NAVSIM/eval_files/starvla_navsim_agent.yaml",
                    "--overwrite",
                ]
            )
            destination = Path(tmp_dir) / NAVSIM_AGENT_CONFIG_RELATIVE_DIR / "starvla_navsim_agent.yaml"
            installed = destination.exists()

        self.assertEqual(exit_code, 0)
        self.assertTrue(installed)


if __name__ == "__main__":
    unittest.main()
