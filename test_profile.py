import unittest

from avatar_synthetic.modules.profile import PROFILE_FIELDS, assess_profile, numeric_model_frame


class ProfileModuleTests(unittest.TestCase):
    def test_completeness_and_deltas_only_use_observations(self):
        values = {field: None for field in PROFILE_FIELDS}
        values.update({
            "age_years": 42,
            "medical_history": "none reported",
            "baseline_systolic_bp": 118,
            "systolic_bp": 110,
            "heart_rate": 75,
        })
        assessment = assess_profile(values)
        self.assertEqual(assessment.engineered_features["delta_systolic_bp"], -8.0)
        self.assertIsNone(assessment.engineered_features["delta_heart_rate"])
        self.assertEqual(assessment.observed_mask["sex_at_birth"], False)
        self.assertGreater(assessment.completeness_score, 0.0)
        self.assertLess(assessment.completeness_score, 1.0)

    def test_model_frame_keeps_missing_values_missing(self):
        assessment = assess_profile({"age_years": 37, "systolic_bp": 120})
        frame = numeric_model_frame(assessment, ["age_years", "systolic_bp", "heart_rate"])
        self.assertEqual(frame.loc[0, "age_years"], 37.0)
        self.assertTrue(frame.loc[0, "heart_rate"] != frame.loc[0, "heart_rate"])


if __name__ == "__main__":
    unittest.main()
