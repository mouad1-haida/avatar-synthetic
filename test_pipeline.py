"""
AVATAR-Synthetic: Unit and Integration Test Suite
Tests:
- Module A: Cohort generation, missingness simulation, subject-level split (no leakage)
- Module B: C-VAE forward pass, reconstruction, sampling, baseline imputers
- Module C: Biological organ-chip phenotype prediction & gene imputation with uncertainty
- Module D: Clinical medical prediction, OOD detection, evidence completeness abstention
- Module E: Clinical Decision Support protocols, contraindications & report generation
"""

import unittest
import numpy as np
import pandas as pd
from avatar_synthetic.data.data_loader import (
    SpaceflightCohortGenerator, inject_realistic_missingness, split_cohort_by_subject
)
from avatar_synthetic.models.baseline_imputers import BaselineImputationSuite
from avatar_synthetic.models.vae_imputer import ConditionalVAE, GenerativeTabularReconstructor
from avatar_synthetic.models.biological_engine import AvatarBiologicalEngine
from avatar_synthetic.models.clinical_engine import ClinicalMedicalEngine
from avatar_synthetic.cdss.clinical_protocols import MedicalDecisionSupportSystem
from avatar_synthetic.evaluation.privacy_audit import SyntheticDataAuditor
from avatar_synthetic.evaluation.metrics import compute_reconstruction_errors


class TestAvatarSyntheticPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = SpaceflightCohortGenerator(seed=123)
        cls.df = gen.generate_cohort(n_subjects=15, samples_per_subject=4)
        cls.train_df, cls.val_df, cls.test_df = split_cohort_by_subject(cls.df, train_frac=0.7, val_frac=0.15)

    def test_module_a_subject_split_no_leakage(self):
        train_subjs = set(self.train_df["subject_id"].unique())
        test_subjs = set(self.test_df["subject_id"].unique())
        val_subjs = set(self.val_df["subject_id"].unique())
        
        # Verify zero subject overlap
        self.assertEqual(len(train_subjs.intersection(test_subjs)), 0)
        self.assertEqual(len(train_subjs.intersection(val_subjs)), 0)
        self.assertEqual(len(val_subjs.intersection(test_subjs)), 0)

    def test_module_a_missingness_masking(self):
        df_masked, mask = inject_realistic_missingness(self.df, missing_rate=0.25, seed=42)
        # Check that mask tracks NaNs exactly
        for col in ["systolic_bp", "heart_rate", "gamma_h2ax_foci"]:
            mismatches = (df_masked[col].isna()) != (~mask[col])
            self.assertEqual(mismatches.sum(), 0)

    def test_module_b_baseline_imputation(self):
        feats = ["systolic_bp", "heart_rate"]
        suite = BaselineImputationSuite(feats)
        suite.fit(self.train_df, strategy="knn")
        df_masked, _ = inject_realistic_missingness(self.test_df, missing_rate=0.20, seed=42)
        df_imp = suite.transform(df_masked, strategy="knn")
        self.assertEqual(df_imp[feats].isna().sum().sum(), 0)

    def test_module_b_cvae_reconstruction_and_generation(self):
        feats = ["systolic_bp", "heart_rate", "gamma_h2ax_foci"]
        conds = ["mission_day", "cum_radiation_mgy"]
        cvae_rec = GenerativeTabularReconstructor(feats, conds, latent_dim=4)
        cvae_rec.fit(self.train_df, epochs=15)
        
        # Missing imputation
        df_masked, _ = inject_realistic_missingness(self.test_df, missing_rate=0.20, seed=42)
        df_imp = cvae_rec.impute_missing(df_masked)
        self.assertEqual(df_imp[feats].isna().sum().sum(), 0)

        # The dashboard submits a partial active telemetry record rather than
        # a full training-row schema.  Missing feature columns must be added
        # as NaN and reconstructed instead of causing a KeyError.
        partial_record = pd.DataFrame([{
            "systolic_bp": 111.0,
            "mission_day": 14.0,
            "cum_radiation_mgy": 8.5,
        }])
        partial_imputed = cvae_rec.impute_missing(partial_record)
        self.assertEqual(partial_imputed.loc[0, "systolic_bp"], 111.0)
        self.assertFalse(partial_imputed[feats].isna().any().any())
        
        # Synthetic scenario generation
        synth = cvae_rec.generate_synthetic_scenario(mission_day=100, radiation_mgy=50.0, n_samples=10)
        self.assertEqual(len(synth), 10)
        self.assertIn("is_synthetic", synth.columns)

    def test_module_c_biological_engine(self):
        bio_engine = AvatarBiologicalEngine(seed=42)
        bio_engine.fit(self.train_df)
        sample = self.train_df.iloc[0].to_dict()
        
        cell_resp = bio_engine.predict_cellular_responses(sample)
        self.assertIn("gamma_h2ax_foci", cell_resp)
        self.assertIn("cell_viability_pct", cell_resp)
        # Verify 95% CI is valid
        self.assertLessEqual(cell_resp["gamma_h2ax_foci"]["ci_lower"], cell_resp["gamma_h2ax_foci"]["ci_upper"])
        
        genes = bio_engine.reconstruct_gene_expression(sample, {"CDKN1A": 1.2})
        self.assertTrue(genes["CDKN1A"]["is_observed"])
        self.assertFalse(genes["ATM"]["is_observed"])

    def test_module_d_clinical_engine_and_abstention(self):
        clin_engine = ClinicalMedicalEngine(seed=42)
        clin_engine.fit(self.train_df)
        sample = self.test_df.iloc[0].to_dict()
        
        # In-distribution evaluation
        res_normal = clin_engine.evaluate_condition("orthostatic_intolerance", sample)
        self.assertFalse(res_normal["abstained"])
        self.assertIn("risk_probability", res_normal)
        
        # Missing cardinal evidence test -> must abstain
        sample_missing = sample.copy()
        sample_missing["systolic_bp"] = None
        res_abstain = clin_engine.evaluate_condition("orthostatic_intolerance", sample_missing)
        self.assertTrue(res_abstain["abstained"])
        self.assertEqual(res_abstain["status"], "ABSTAINED_MISSING_EVIDENCE")

        # Out-of-distribution test -> must abstain
        sample_ood = sample.copy()
        sample_ood["systolic_bp"] = 280.0
        sample_ood["heart_rate"] = 210.0
        res_ood = clin_engine.evaluate_condition("orthostatic_intolerance", sample_ood)
        self.assertTrue(res_ood["abstained"])
        self.assertEqual(res_ood["status"], "ABSTAINED_OOD")

    def test_module_e_cdss_protocols(self):
        cdss = MedicalDecisionSupportSystem()
        clin_eval = {
            "status": "EVALUATED",
            "risk_level": "HIGH",
            "risk_probability": 0.85,
            "key_attributions": [{"feature": "systolic_bp", "value": 85.0}]
        }
        guidance = cdss.generate_clinical_guidance("orthostatic_intolerance", clin_eval)
        self.assertEqual(guidance["risk_level"], "HIGH")
        self.assertTrue(guidance["urgent_escalation"])
        self.assertIn("Midodrine", guidance["medication_reference"]["primary_agent"])


if __name__ == "__main__":
    unittest.main()
