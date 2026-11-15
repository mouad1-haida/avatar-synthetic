import unittest

import numpy as np
import pandas as pd

from avatar_synthetic.models.biological_response import GSE97368RadiationRegressor


class BiologicalResponseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        index = [f"sample_{i}" for i in range(8)]
        dose = np.array([0, 0.1] * 4)
        signal = dose[:, None] * np.array([5.0, 3.0, 1.0])
        self.expression = pd.DataFrame(signal + rng.normal(0, 0.05, (8, 3)), index=index, columns=["p1", "p2", "p3"])
        self.metadata = pd.DataFrame({
            "donor": list("AABBCCDD"),
            "dose_gy": dose,
        }, index=index)

    def test_donor_held_out_evaluation_and_prediction(self):
        model = GSE97368RadiationRegressor(n_probes=3, random_state=4)
        metrics = model.evaluate(self.expression, self.metadata)
        self.assertEqual(metrics.n_donors, 4)
        self.assertGreaterEqual(metrics.mae_gy, 0.0)
        result = model.predict_held_out_donor(self.expression, self.metadata, "sample_0")
        self.assertIn("predicted_assigned_condition_gy", result)
        self.assertIn("COMPUTATIONAL PREDICTION", result["label"])


if __name__ == "__main__":
    unittest.main()
