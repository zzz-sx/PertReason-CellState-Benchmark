import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_path_coverage import status_for, report


class CoverageTests(unittest.TestCase):
    def test_status_precedence_and_zero_hop(self):
        self.assertEqual(status_for((), None, ()), "no_start")
        self.assertEqual(status_for((1,), None, ()), "no_target")
        self.assertEqual(status_for((1,), 2, ()), "unreachable")
        self.assertEqual(status_for((1,), 1, ((1,),)), "zero_hop")
        self.assertEqual(status_for((1,), 2, ((1, 2),)), "nonzero_hop")

    def test_paired_metrics_and_separate_denominators(self):
        row = dict(sample_id="a", source="Tahoe-100M", ground_truth="up",
                   intervention_type="chemical", perturbation="example")
        cases = {"a": {"original": ((), 2, ()), "curated": ((1,), 2, ((1,2),))}}
        result = report([row], cases, ["original", "curated"])
        metrics = {r["profile"]: r for r in result["metrics"] if r["stratum"]=="all"}
        self.assertEqual(metrics["original"]["target_rate"], 1)
        self.assertEqual(metrics["curated"]["nonzero_hop_rate"], 1)
        self.assertEqual(metrics["curated"]["mean_hops_per_candidate_path"], 1)
        self.assertEqual(next(r for r in result["deltas_vs_original"] if r["stratum"]=="all")["gained_nonzero_hop"],1)


if __name__ == "__main__":
    unittest.main()
