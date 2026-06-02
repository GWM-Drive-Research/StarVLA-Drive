import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from starVLA.model.framework import base_framework
from starVLA.model.tools import FRAMEWORK_REGISTRY


class FrameworkLazyRegistrationTest(unittest.TestCase):
    def test_driving_smoke_framework_builds_without_heavy_framework_imports(self) -> None:
        module_path = "starVLA.model.framework.reproductions.driving_trajectory_smoke"
        missing = object()
        saved_registry = dict(FRAMEWORK_REGISTRY._registry)
        saved_imported = base_framework._FRAMEWORKS_IMPORTED
        saved_module = sys.modules.get(module_path, missing)
        real_import_module = base_framework.importlib.import_module

        def guarded_import(module_path: str, package: str | None = None):
            if ".VLM4A." in module_path or ".WM4A." in module_path:
                raise AssertionError(f"heavy framework import attempted: {module_path}")
            return real_import_module(module_path, package)

        try:
            FRAMEWORK_REGISTRY._registry.clear()
            FRAMEWORK_REGISTRY._registry.update(
                {
                    key: value
                    for key, value in saved_registry.items()
                    if not key.startswith("Driving") and not key.endswith("Compat")
                }
            )
            sys.modules.pop(module_path, None)
            base_framework._FRAMEWORKS_IMPORTED = False

            cfg = SimpleNamespace(
                framework=SimpleNamespace(
                    name="DrivingTrajectorySmoke",
                    action_horizon=3,
                    action_dim=6,
                )
            )
            with mock.patch.object(base_framework.importlib, "import_module", side_effect=guarded_import):
                model = base_framework.build_framework(cfg)

            self.assertEqual(type(model).__name__, "DrivingTrajectorySmoke")
            self.assertIn("DrivingTrajectorySmoke", FRAMEWORK_REGISTRY._registry)
        finally:
            if saved_module is missing:
                sys.modules.pop(module_path, None)
            else:
                sys.modules[module_path] = saved_module
            FRAMEWORK_REGISTRY._registry.clear()
            FRAMEWORK_REGISTRY._registry.update(saved_registry)
            base_framework._FRAMEWORKS_IMPORTED = saved_imported


if __name__ == "__main__":
    unittest.main()
