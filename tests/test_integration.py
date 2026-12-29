"""Check HolterReader stage order and root evidence handoff without model calls."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from holter_reader.api_key_guard import validate_api_key
from run_holter_reader import main
from holter_reader.reporting.pipeline import attach_aggregation_evidence


class HolterReaderIntegrationTests(unittest.TestCase):
    def test_non_ascii_api_key_is_rejected_before_retry(self):
        with self.assertRaisesRegex(ValueError, "non-ASCII"):
            validate_api_key("填入原命令中的密钥")

    def test_aggregation_runs_between_leaf_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            beats, edf, truth = (root / name for name in ("beats.csv", "ecg.edf", "truth.csv"))
            for path in (beats, edf, truth):
                path.write_text("test", encoding="utf-8")
            commands = []

            def fake_run(command, **_kwargs):
                commands.append(command)
                if command[1:3] == ["-m", "holter_reader.exploration.cli"]:
                    ate_dir = Path(command[command.index("--out") + 1])
                    ate_dir.mkdir(parents=True)
                    (ate_dir / "het_tree.json").write_text(json.dumps({
                        "schema": "holter_reader_het_v1", "beats_csv": str(beats),
                        "edf_path": str(edf), "nodes": [
                            {"node_type": "leaf", "mode": "leaf_resolution", "node_id": "root"}],
                    }), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with patch.dict("os.environ", {"HOLTER_AGENT_LLM_API_KEY": "test-key"}), \
                    patch("run_holter_reader.subprocess.run", side_effect=fake_run):
                self.assertEqual(main(["--beats-csv", str(beats), "--edf", str(edf),
                                       "--out", str(root / "out")]), 0)
            self.assertEqual(len(commands), 4)
            ate = commands[0]
            self.assertEqual(ate[ate.index("--thinking") + 1], "disabled")
            self.assertEqual(ate[ate.index("--temperature") + 1], "0.6")
            self.assertEqual(commands[1][1:3], ["-m", "holter_reader.leaf_resolution.batch"])
            self.assertIn("resolver", commands[1])
            self.assertEqual(commands[2][1:3], ["-m", "holter_reader.aggregation.aggregator"])
            self.assertEqual(commands[3][1:3], ["-m", "holter_reader.reporting.pipeline"])
            self.assertIn("--aggregated-het", commands[3])

    def test_root_evidence_is_attached_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tree.json"
            path.write_text(json.dumps({"schema": "holter_reader_aggregation_v1",
                "root_id": "root", "decisions": {"root": {
                    "decision": "AGGREGATION_DONE", "rhythm_description": "节律综合",
                    "supporting_evidence": ["e1"], "outputs": {"event_summary_json": "stats.json"},
                }}}), encoding="utf-8")
            packets = {"packets": {"dominant_rhythm": {"tool_evidence": []}}}
            self.assertTrue(attach_aggregation_evidence(packets, path))
            self.assertFalse(attach_aggregation_evidence(packets, path))
            item = packets["packets"]["dominant_rhythm"]["tool_evidence"][0]
            self.assertEqual(item["root_node_id"], "root")
            self.assertEqual(item["rhythm_description"], "节律综合")


if __name__ == "__main__":
    unittest.main()
