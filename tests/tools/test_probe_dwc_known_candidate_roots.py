import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.probe_dwc_known_candidate_roots import (
    FORMAT_VERSION,
    main,
    probe_known_candidate_roots,
    render_markdown_probe,
)


class ProbeDwcKnownCandidateRootsTest(unittest.TestCase):
    def test_probe_reports_standard_and_nonstandard_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            av2_empty = root / "av2"
            av2_standard = root / "argoverse2" / "sensor" / "train"
            kitti_partial = root / "kitti360_partial"
            kitti_standard = root / "kitti360_raw"
            av2_empty.mkdir()
            av2_standard.mkdir(parents=True)
            (kitti_partial / "data_2d_raw").mkdir(parents=True)
            for dirname in ("data_2d_raw", "data_3d_raw", "data_poses", "calibration"):
                (kitti_standard / dirname).mkdir(parents=True)

            payload = probe_known_candidate_roots(
                av2_roots=[av2_empty, av2_standard.parents[1]],
                kitti360_roots=[kitti_partial, kitti_standard],
                max_depth=3,
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["candidate_roots"], 4)
        self.assertEqual(payload["summary"]["existing_roots"], 4)
        self.assertEqual(payload["summary"]["av2_standard_sensor_roots"], 1)
        self.assertEqual(payload["summary"]["kitti360_standard_roots"], 1)
        self.assertEqual(payload["summary"]["kitti360_partial_roots"], 1)
        self.assertEqual(payload["summary"]["trajectory_action_ready_roots"], 2)
        self.assertEqual(payload["summary"]["blocked_reason"], "standard_layout_found")

    def test_public_safe_output_redacts_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            av2 = root / "argoverse2" / "sensor" / "train"
            av2.mkdir(parents=True)

            payload = probe_known_candidate_roots(
                av2_roots=[av2.parents[1]],
                public_safe=True,
            )
            encoded = json.dumps(payload, sort_keys=True)
            markdown = render_markdown_probe(payload)

        self.assertNotIn(tmp_dir, encoded)
        self.assertNotIn(tmp_dir, markdown)
        self.assertIn("<argoverse2-candidate-1>", encoded)
        self.assertTrue(payload["rows"][0]["path_redacted"])

    def test_probe_marks_existing_nonstandard_candidates_as_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            av2 = root / "argoverse_hf_unstructed"
            kitti = root / "kitti360_fallback"
            av2.mkdir()
            kitti.mkdir()

            payload = probe_known_candidate_roots(av2_roots=[av2], kitti360_roots=[kitti])

        self.assertEqual(payload["summary"]["existing_roots"], 2)
        self.assertEqual(payload["summary"]["trajectory_action_ready_roots"], 0)
        self.assertEqual(payload["summary"]["blocked_reason"], "known_candidates_not_standard_raw_layout")

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            candidate = root / "kitti360_raw"
            output_json = root / "probe.json"
            output_md = root / "probe.md"
            for dirname in ("data_2d_raw", "data_3d_raw", "data_poses", "calibration"):
                (candidate / dirname).mkdir(parents=True)

            exit_code = main(
                [
                    "--kitti360-root",
                    str(candidate),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["kitti360_standard_roots"], 1)
        self.assertIn("KITTI-360 standard raw roots: 1", markdown)


if __name__ == "__main__":
    unittest.main()
