import ast
import unittest
from pathlib import Path

from starVLA.tools.validate_manifest import PRIVATE_PATH_MARKERS

PUBLIC_CONFIG_ROOTS = (
    Path("examples/NAVSIM"),
    Path("examples/nuScenes"),
    Path("examples/WaymoE2E"),
    Path("examples/Bench2Drive"),
    Path("examples/Argoverse2"),
    Path("examples/nuPlan"),
    Path("examples/KITTI360"),
    Path("examples/PandaSet"),
)

FORBIDDEN_NATIVE_WRAPPERS = (
    Path("starVLA/domains"),
    Path("starVLA/driving"),
    Path("examples/Driving"),
)

RUNTIME_IMPORT_ROOTS = (
    Path("starVLA/adapters"),
    Path("starVLA/canonical"),
    Path("starVLA/dataloader"),
    Path("starVLA/eval"),
    Path("starVLA/model/framework/reproductions"),
    Path("starVLA/model/modules"),
    Path("starVLA/tools"),
    Path("tests"),
)


class PublicPathHygieneTest(unittest.TestCase):
    def test_public_driving_yaml_files_do_not_contain_private_paths(self) -> None:
        yaml_files = [
            path
            for root in PUBLIC_CONFIG_ROOTS
            for path in root.rglob("*")
            if path.suffix in {".yaml", ".yml"}
        ]
        self.assertTrue(yaml_files)

        offenders: list[str] = []
        for path in yaml_files:
            text = path.read_text(encoding="utf-8")
            for marker in PRIVATE_PATH_MARKERS:
                if marker in text:
                    offenders.append(f"{path}: {marker}")

        self.assertEqual(offenders, [])

    def test_native_driving_layout_has_no_wrapper_directories(self) -> None:
        offenders = [str(path) for path in FORBIDDEN_NATIVE_WRAPPERS if path.exists()]

        self.assertEqual(offenders, [])

    def test_runtime_code_does_not_import_wrapper_driving_packages(self) -> None:
        patterns = ("starVLA.domains", "starVLA.driving", "domains.driving")
        offenders: list[str] = []
        for root in RUNTIME_IMPORT_ROOTS:
            for path in root.rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    for module in _imported_modules(node):
                        if any(module == pattern or module.startswith(f"{pattern}.") for pattern in patterns):
                            offenders.append(f"{path}: {module}")

        self.assertEqual(offenders, [])


def _imported_modules(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Import):
        return tuple(alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module,) if node.module is not None else ()
    return ()


if __name__ == "__main__":
    unittest.main()
