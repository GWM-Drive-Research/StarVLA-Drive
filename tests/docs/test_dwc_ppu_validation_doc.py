import unittest
from pathlib import Path

from starVLA.tools.run_latest_public_source_dwc_gate import (
    LATEST_PUBLIC_SOURCE_FRAMEWORKS,
    LATEST_PUBLIC_SOURCE_GATE_SPECS,
)

DOC_PATH = Path("docs/dwc_ppu_validation.md")


class DwcPpuValidationDocTest(unittest.TestCase):
    def test_latest_public_source_gate_doc_matches_current_runner(self) -> None:
        doc = DOC_PATH.read_text(encoding="utf-8")

        self.assertIn("27 framework rows", doc)
        self.assertIn("54 framework-device rows", doc)
        self.assertIn("STARVLA_DWC_NUPLAN_MANIFEST", doc)
        self.assertIn("STARVLA_DWC_NUPLAN_ROOT", doc)
        self.assertIn("STARVLA_DWC_NUPLAN_WINDOW_ROOT", doc)
        self.assertIn("STARVLA_DWC_CODE_ROOT", doc)
        self.assertIn("STARVLA_DWC_RUN_ROOT", doc)
        self.assertIn("STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT", doc)
        self.assertIn("STARVLA_DWC_NUSCENES_TRAIN_MANIFEST", doc)
        self.assertIn("STARVLA_DWC_NUSCENES_VAL_MANIFEST", doc)
        self.assertIn("STARVLA_DWC_KITTI360_MANIFEST", doc)
        self.assertIn("STARVLA_DWC_KITTI360_ROOT", doc)
        self.assertIn("STARVLA_DWC_KITTI360_WINDOW_ROOT", doc)
        self.assertIn("starVLA.tools.submit_nuscenes_full_dlc", doc)
        self.assertIn("50k-step training", doc)
        self.assertIn("OpenDriveVLACompat", doc)
        self.assertIn("FSDriveCompat", doc)
        self.assertIn("ColaVLACompat", doc)
        self.assertIn("DWC_AV2_SEARCH_ROOT", doc)
        self.assertIn("DWC_KITTI360_SEARCH_ROOT", doc)
        self.assertIn("DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT", doc)
        self.assertIn("--kitti360-manifest", doc)
        self.assertIn("--kitti360-root", doc)
        self.assertIn("starVLA.tools.probe_dwc_known_candidate_roots", doc)
        self.assertIn("dwc_known_candidate_structure_probe.json", doc)
        self.assertIn("dwc_gate_inputs_p2_20260526_v2.json", doc)
        self.assertIn("dwc_known_candidate_structure_probe_20260526.json", doc)
        self.assertIn("trajectory_action_ready_candidates=0", doc)
        self.assertIn("0 AV2 standard sensor roots", doc)
        self.assertIn("0 KITTI-360 standard raw roots", doc)
        self.assertIn("only_pretraining_or_nonstandard_candidates_found", doc)

        for spec in LATEST_PUBLIC_SOURCE_GATE_SPECS:
            with self.subTest(dataset=spec.dataset):
                self.assertIn(spec.dataset, doc)

        for framework in LATEST_PUBLIC_SOURCE_FRAMEWORKS:
            with self.subTest(framework=framework):
                self.assertIn(framework, doc)

    def test_latest_public_source_gate_doc_does_not_reference_old_slice(self) -> None:
        doc = DOC_PATH.read_text(encoding="utf-8")

        stale_phrases = (
            "latest-eight",
            "six rows added",
            "14 framework-device rows",
            "STARVLA_NEW_OPEN_VLA_DWC_GATE",
        )
        for phrase in stale_phrases:
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, doc)


if __name__ == "__main__":
    unittest.main()
