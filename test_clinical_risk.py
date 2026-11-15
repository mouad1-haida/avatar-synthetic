import unittest

from avatar_synthetic.data.clinical_synthetic import CLINICAL_FEATURES, generate_synthetic_symptom_cohort
from avatar_synthetic.models.clinical_risk import ClinicalRiskDemo


class ClinicalRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = generate_synthetic_symptom_cohort(n_people=500, seed=7)
        cls.demo = ClinicalRiskDemo(random_state=7)
        cls.split = cls.demo.split_by_individual(cls.cohort)
        cls.demo.fit(cls.split)

    def test_split_and_metric_table(self):
        self.assertFalse(set(self.split.train.person_id).intersection(self.split.test.person_id))
        self.assertEqual(len(self.demo.metrics), 5)
        self.assertTrue((self.demo.metrics["roc_auc"] >= 0).all())

    def test_abstains_when_profile_is_incomplete(self):
        result = self.demo.assess({"age_years": 38, "temperature_c": 37.1})
        self.assertTrue(result["abstained"])
        self.assertIn("INSUFFICIENT DATA", result["status"])

    def test_assesses_complete_in_distribution_profile(self):
        row = self.split.test.iloc[0]
        profile = {feature: row[feature] for feature in CLINICAL_FEATURES}
        result = self.demo.assess(profile)
        self.assertFalse(result["abstained"])
        self.assertEqual(len(result["conditions"]), 5)
        explanation = self.demo.shap_explanation(profile, "appendicitis")
        self.assertEqual(len(explanation), len(CLINICAL_FEATURES))


if __name__ == "__main__":
    unittest.main()
