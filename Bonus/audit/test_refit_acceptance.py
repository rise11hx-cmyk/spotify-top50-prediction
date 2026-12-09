"""Exercise refit acceptance on a four-track panel without fitting any model."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from acceptance import lr_refit, tabm_refit


class RefitAcceptanceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.report = Path(directory.name) / "result.json"
        self.scores = np.array([.1, .2, .7, .9])
        self.labels = np.array([0, 0, 1, 1])
        self.cutoff = .7

    def tabm(self, new, *, same_device, weight_error):
        frames = [("D", self.labels, self.scores, new, self.cutoff)]
        return tabm_refit(self.report, weight_error, frames, same_device, {})

    def lr(self, new):
        return lr_refit(self.report, self.scores, new, self.scores >= self.cutoff,
                        self.cutoff, self.cutoff, "1.7.1")

    def expect_rejection(self, criterion, function, *args, **kwargs):
        with self.assertRaises(ValueError):
            function(*args, **kwargs)
        evidence = json.loads(self.report.read_text())
        self.assertEqual(evidence["status"], "failed")
        self.assertIn(criterion, evidence["failed_checks"])

    def test_same_environment_requires_identical_weights(self):
        self.assertEqual(self.tabm(self.scores, same_device=True, weight_error=0)["status"], "passed")
        self.expect_rejection("max_absolute_weight_error", self.tabm, self.scores,
                              same_device=True, weight_error=1e-4)

    def test_different_environment_detects_ranking_reversal(self):
        self.assertEqual(self.tabm(self.scores + 1e-7, same_device=False, weight_error=.1)["status"], "passed")
        self.expect_rejection("D_abs_ap_difference", self.tabm, self.scores[::-1],
                              same_device=False, weight_error=.1)

    def test_lr_detects_score_drift_without_changed_alerts(self):
        new = self.scores.copy()
        new[0] += .02
        self.expect_rejection("max_score_error", self.lr, new)

    def test_lr_rejects_small_difference_that_changes_one_alert(self):
        self.assertEqual(self.lr(self.scores)["status"], "passed")
        new = self.scores.copy()
        new[2] -= 1e-7
        self.expect_rejection("changed_alerts", self.lr, new)

    def test_nonfinite_cutoff_is_reported(self):
        self.expect_rejection("cutoff_error", lr_refit, self.report, self.scores, self.scores,
                              self.scores >= self.cutoff, np.nan, self.cutoff, "1.7.1")


if __name__ == "__main__":
    unittest.main()
