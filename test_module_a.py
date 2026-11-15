"""
Unit Tests for Module A: Astronaut Profile & Feature Engineering
"""

import unittest
import numpy as np
import pandas as pd
from avatar_synthetic.module_a_profile import (
    AstronautProfile, AstronautCohortManager, CORE_CLINICAL_FIELDS
)


class TestModuleAProfile(unittest.TestCase):
    def test_observed_vs_missing_tracking(self):
        profile = AstronautProfile(
            astronaut_id="ASTRO-001",
            age=44.0,
            sex="M",
            current_hr=85.0,
            current_sbp=120.0,
            # current_dbp and lab values omitted (None)
        )
        status = profile.get_observation_status()
        self.assertEqual(status["age"], "OBSERVED")
        self.assertEqual(status["sex"], "OBSERVED")
        self.assertEqual(status["current_hr"], "OBSERVED")
        self.assertEqual(status["current_sbp"], "OBSERVED")
        self.assertEqual(status["current_dbp"], "MISSING")
        self.assertEqual(status["wbc_count_k"], "MISSING")

    def test_baseline_deltas_computation(self):
        profile = AstronautProfile(
            astronaut_id="ASTRO-002",
            baseline_hr=60.0,
            current_hr=78.0,
            baseline_sbp=115.0,
            current_sbp=125.0,
            baseline_temp_c=36.7,
            current_temp_c=37.9,
            # baseline_dbp is None
            current_dbp=80.0
        )
        deltas = profile.compute_baseline_deltas()
        self.assertEqual(deltas["delta_hr_bpm"], 18.0)
        self.assertEqual(deltas["delta_sbp_mmhg"], 10.0)
        self.assertAlmostEqual(deltas["delta_temp_c"], 1.2, places=2)
        self.assertIsNone(deltas["delta_dbp_mmhg"])

    def test_data_completeness_score(self):
        # Incomplete profile
        profile = AstronautProfile(
            astronaut_id="ASTRO-003",
            age=38.0,
            sex="F",
            current_hr=70.0
        )
        comp = profile.compute_data_completeness()
        self.assertLess(comp["overall_completeness_pct"], 30.0)
        self.assertFalse(comp["is_sufficient_for_clinical_inference"])

        # Complete profile
        full_kwargs = {f: 1.0 for f in CORE_CLINICAL_FIELDS if f not in ["sex", "astronaut_id"]}
        full_kwargs["sex"] = "M"
        full_kwargs["astronaut_id"] = "ASTRO-004"
        full_profile = AstronautProfile(**full_kwargs)
        full_comp = full_profile.compute_data_completeness()
        self.assertEqual(full_comp["overall_completeness_pct"], 100.0)
        self.assertTrue(full_comp["is_sufficient_for_clinical_inference"])

    def test_subject_level_partitioning_no_leakage(self):
        mgr = AstronautCohortManager(seed=42)
        cohort = mgr.generate_synthetic_analog_cohort(n_astronauts=30, records_per_astronaut=3)
        self.assertEqual(len(cohort), 90)

        train_df, val_df, test_df = mgr.split_by_subject(cohort, train_frac=0.7, val_frac=0.15, test_frac=0.15)
        
        train_subjs = set(train_df["astronaut_id"].unique())
        val_subjs = set(val_df["astronaut_id"].unique())
        test_subjs = set(test_df["astronaut_id"].unique())

        # Assert no subject leakage
        self.assertEqual(len(train_subjs.intersection(val_subjs)), 0)
        self.assertEqual(len(train_subjs.intersection(test_subjs)), 0)
        self.assertEqual(len(val_subjs.intersection(test_subjs)), 0)


if __name__ == "__main__":
    unittest.main()
