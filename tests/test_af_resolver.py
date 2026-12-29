"""AF screen must survive template voting and remain separate from N_auto."""
from __future__ import annotations

import pandas as pd
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path


from holter_reader.workspace.het import NodeMemory
from holter_reader.workspace.repository import DataRepository
from holter_reader.leaf_resolution.af_resolver import AFProtectedLeafTools

class AFProtectionTests(unittest.TestCase):
    def test_refined_af_core_does_not_enter_auto_n(self):
        times = pd.date_range("2025-01-01", periods=105, freq="s")
        orders = list(range(1, 106))
        frame = pd.DataFrame({"beat_order": orders, "r_timestamp": times,
                              "rr_prev_ms": 1000, "valid": True})
        node = SimpleNamespace(node_id="leaf", start_time=times[0], end_time=times[-1],
                               memory=NodeMemory.empty())
        with tempfile.TemporaryDirectory() as directory:
            tools = AFProtectedLeafTools(frame, DataRepository(Path(directory), Path("beats.csv")),
                                         node, edf_path=None)
            # A single normal template spans both the protected core and its flanks.
            tools.protected_af_orders = set(orders[5:100])
            tools.protected_af_intervals = [{"start_time": str(times[5]), "end_time": str(times[100])}]
            tools.template_profiles = {1: {"beat_count": len(orders), "beat_orders": orders, "template_id": 1}}
            tools.template_id_by_order = dict.fromkeys(orders, 1)
            for name in ("classify_template_rr", "cluster_leaf_buckets"):
                result = tools.handle(name, {})
                self.assertTrue(result.get("ok"), result)
            af = next(bucket for bucket in tools.buckets.values() if bucket.candidate_group == "AF")
            normal = next(bucket for bucket in tools.buckets.values()
                          if bucket.features.get("bucket_method") == "template_auto_N")
            self.assertEqual(len(af.beat_orders), 95)
            self.assertFalse(set(af.beat_orders) & set(normal.beat_orders))
            owned = [order for bucket in tools.buckets.values() for order in bucket.beat_orders]
            self.assertEqual(len(owned), len(tools.leaf))
            self.assertEqual(len(set(owned)), len(owned))
            rejected = tools.handle("assign_bucket_labels", {"assignments": [
                {"bucket_id": af.bucket_id, "symbol": "Af", "reason": "test"}]})
            self.assertFalse(rejected.get("ok"))
            self.assertIn("get_bucket_featuredb", rejected["error"])


if __name__ == "__main__":
    unittest.main()
