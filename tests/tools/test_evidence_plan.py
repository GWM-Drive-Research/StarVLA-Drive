import json
import unittest

from starVLA.algorithm_execution_plan import execution_step_ids as algorithm_step_ids
from starVLA.evidence_plan import build_evidence_contracts, evidence_ids, markdown_table
from starVLA.gate_execution_plan import execution_step_ids as gate_step_ids
from starVLA.tools.export_review_plan import render_review_plan


class EvidencePlanTest(unittest.TestCase):
    def test_evidence_contracts_cover_every_execution_step(self) -> None:
        contracts = build_evidence_contracts()

        self.assertEqual(
            {contract.source_step_id for contract in contracts},
            {*gate_step_ids(), *algorithm_step_ids()},
        )
        self.assertEqual(len(evidence_ids()), len(gate_step_ids()) + len(algorithm_step_ids()))

    def test_every_contract_has_verifiable_artifact_rules(self) -> None:
        for contract in build_evidence_contracts():
            with self.subTest(evidence_id=contract.evidence_id):
                self.assertTrue(contract.required_artifacts)
                self.assertTrue(contract.validation_commands)
                self.assertTrue(contract.success_criteria)
                self.assertTrue(contract.claim_unlocked)
                self.assertTrue(contract.storage_policy)
                self.assertIn(contract.source_kind, {"dataset_gate", "algorithm_step"})

    def test_markdown_table_contains_gate_and_algorithm_contracts(self) -> None:
        table = markdown_table()

        self.assertIn("G0-public-fixture-trainability", table)
        self.assertIn("A0-navsim-baselines", table)
        self.assertIn("Required Artifacts", table)
        self.assertIn("Storage Policy", table)

    def test_review_packet_exports_evidence_contracts(self) -> None:
        payload = json.loads(render_review_plan(output_format="json"))
        markdown = render_review_plan(output_format="markdown")

        self.assertIn("evidence_contracts", payload)
        self.assertEqual(len(payload["evidence_contracts"]), len(build_evidence_contracts()))
        self.assertIn("## Evidence Contract Matrix", markdown)
        self.assertIn("evidence:G0-public-fixture-trainability", markdown)
        self.assertIn("evidence:A0-navsim-baselines", markdown)


if __name__ == "__main__":
    unittest.main()
