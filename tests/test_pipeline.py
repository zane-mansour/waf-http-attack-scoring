import unittest

import pandas as pd

from waf_scoring.data import add_binary_target
from waf_scoring.pipeline import build_char_vectorizer


class PipelineTests(unittest.TestCase):
    def test_binary_target_marks_only_normal_as_negative(self):
        frame = pd.DataFrame({"request": ["a", "b"], "label": [0, 3]})
        out = add_binary_target(frame)
        self.assertEqual(out["y"].tolist(), [0, 1])

    def test_char_vectorizer_builds_sparse_features(self):
        vectorizer = build_char_vectorizer()
        matrix = vectorizer.fit_transform(
            ["GET /?q=<script>alert(1)</script>", "GET /?q=hello"]
        )
        self.assertEqual(matrix.shape[0], 2)
        self.assertGreater(matrix.nnz, 0)


if __name__ == "__main__":
    unittest.main()
