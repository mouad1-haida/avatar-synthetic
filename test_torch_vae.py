import unittest

import numpy as np
import pandas as pd

from avatar_synthetic.models.torch_vae import TorchVAEImputer


class TorchVAEImputerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.df = pd.DataFrame({
            "person_id": [f"p_{index}" for index in range(36)],
            "a": rng.normal(size=36),
            "b": rng.normal(size=36),
            "c": rng.normal(size=36),
        })

    def test_group_split_and_partial_imputation(self):
        imputer = TorchVAEImputer(["a", "b", "c"], latent_dim=2, random_state=3)
        train, validation, test = imputer.split_by_individual(self.df, "person_id")
        self.assertFalse(set(train.person_id).intersection(test.person_id))
        self.assertFalse(set(train.person_id).intersection(validation.person_id))
        imputer.fit(train, validation, epochs=4)
        output, labels = imputer.impute(pd.DataFrame([{"a": 1.25, "b": np.nan}]))
        self.assertEqual(output.loc[0, "a"], 1.25)
        self.assertFalse(output.isna().any().any())
        self.assertEqual(labels.loc[0, "a"], "OBSERVED")
        self.assertEqual(labels.loc[0, "b"], "SYNTHETIC (VAE ESTIMATE)")


if __name__ == "__main__":
    unittest.main()
