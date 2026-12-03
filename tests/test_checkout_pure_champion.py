from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.checkout_features_v2 import build_checkout_features_v2, compute_causal_user_stream_features
from scripts.checkout_neural_backbones import TabularPLRResNetClassifier
from scripts.checkout_pure_champion import combine_pure_scores
from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_NUMERIC
from scripts.generate_checkout_data import generate_checkout_dataset


class CheckoutPureChampionTests(unittest.TestCase):
    def test_synthetic_generator_matches_checkout_schema_and_bounds(self):
        df = generate_checkout_dataset(n_users=40, seed=123, boundary_focus=0.2)
        expected = {
            "transaction_id", "user_id", "transaction_time", "is_fraud",
            *CHECKOUT_NUMERIC, *CHECKOUT_CATEGORICAL,
        }
        self.assertEqual(set(df.columns), expected)
        self.assertGreaterEqual(len(df), 40 * 40)
        self.assertEqual(set(df["is_fraud"].unique()), {0, 1})
        self.assertTrue((df.loc[df["is_fraud"] == 0, "amount"] >= 5.0).all())
        self.assertTrue(np.isfinite(df[list(CHECKOUT_NUMERIC)].to_numpy()).all())

    def test_stateless_features_are_identical_single_row_vs_batch_and_handle_missing(self):
        df = generate_checkout_dataset(n_users=10, seed=77)
        X_batch, layout = build_checkout_features_v2(df, include_causal_stream=False)
        X_single, _ = build_checkout_features_v2(df.iloc[[5]].drop(columns=["user_id"]), layout=layout)
        np.testing.assert_allclose(X_single[0], X_batch[5], rtol=0, atol=1e-6)

        with_nan = df.iloc[:3].copy()
        with_nan.loc[with_nan.index[0], "avs_match"] = np.nan
        with_nan.loc[with_nan.index[1], "country"] = None
        X_nan, _ = build_checkout_features_v2(with_nan, layout=layout)
        self.assertTrue(np.isfinite(X_nan).all())
        self.assertEqual(float(X_nan[0, -1]), 1.0)

    def test_causal_stream_excludes_current_tied_and_future_events(self):
        rows = pd.DataFrame({
            "user_id": [1, 1, 1, 2],
            "transaction_time": [
                "2024-05-02T00:00:00Z",
                "2024-05-01T00:00:00Z",
                "2024-05-01T00:00:00Z",
                "2024-05-01T00:00:00Z",
            ],
            "amount": [100.0, 2.5, 60.0, 50.0],
            "avg_amount_user": [80.0, 80.0, 80.0, 50.0],
            "shipping_distance_km": [100.0, 100.0, 100.0, 100.0],
            "avs_match": [1, 0, 1, 1],
            "cvv_result": [1, 0, 1, 1],
            "three_ds_flag": [1, 0, 1, 1],
            "country": ["US", "US", "US", "US"],
            "bin_country": ["US", "US", "US", "US"],
        })
        cs = compute_causal_user_stream_features(rows)
        # Row 0 (May 2) sees 2 strictly earlier events (one with amount=2.5 < 5.0); tied May 1 rows see 0 prior events
        self.assertEqual(cs[:, 0].tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(float(cs[0, 2]), 1.0)
        self.assertEqual(cs[1:, 2].tolist(), [0.0, 0.0, 0.0])

    def test_pure_numpy_neural_inference_and_score_combination(self):
        rng = np.random.default_rng(9)
        X = rng.standard_normal((256, 52)).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 1.2).astype(np.float32)
        clf = TabularPLRResNetClassifier(
            n_continuous=20, n_frequencies=4, hidden_dim=32, n_blocks=1, epochs=3, batch_size=128, seed=9,
        ).fit(X, y)
        probs = clf.predict_proba(X[:16])
        self.assertEqual(probs.shape, (16, 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(16), atol=1e-6)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        combined = combine_pure_scores(
            {"a": np.array([0.1, 0.9]), "b": np.array([0.2, 0.8])},
            {"backbone_order": ["a", "b"], "weights": [0.6, 0.4], "logit_scale": 1.0, "logit_mix_alpha": 0.65},
        )
        self.assertEqual(combined.shape, (2,))
        self.assertLess(combined[0], 0.2)
        self.assertGreater(combined[1], 0.8)


if __name__ == "__main__":
    unittest.main()
