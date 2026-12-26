import unittest

import numpy as np

from waf_scoring.metrics import classification_metrics, threshold_at_fpr


class MetricsTests(unittest.TestCase):
    def test_threshold_at_fpr_selects_benign_quantile(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
        self.assertEqual(threshold_at_fpr(y, scores, 0.5), 0.25)

    def test_classification_metrics_counts_and_rates(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.4, 0.6, 0.2])
        out = classification_metrics(y, scores, 0.5)
        self.assertEqual(out["tp"], 1)
        self.assertEqual(out["fp"], 0)
        self.assertEqual(out["fn"], 1)
        self.assertEqual(out["tn"], 2)
        self.assertEqual(out["recall"], 0.5)
        self.assertEqual(out["fpr"], 0.0)
        self.assertEqual(out["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
