"""
AVATAR-Synthetic: Module A - Astronaut Profile & Feature Engineering
Handles:
- Input schema for astronaut demographics, medical history, baseline vitals,
  current telemetry, clinical symptoms, mission exposure, and laboratory tests.
- Explicit field-level tracking of OBSERVED vs. MISSING data.
- Feature engineering: Delta (Δ) from personal baseline (ΔHR, ΔSBP, ΔDBP, ΔTemp).
- Data completeness scoring (0% - 100%).
- Subject-level cohort partitioning ensuring zero data leakage across splits.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd


# Core clinical fields monitored in exploration spaceflight
CORE_CLINICAL_FIELDS = [
    # Demographics
    "age", "sex",
    # History
    "prior_missions", "prior_kidney_stones", "prior_appendectomy", "cardiovascular_history",
    # Baseline Vitals
    "baseline_hr", "baseline_sbp", "baseline_dbp", "baseline_temp_c",
    # Current Vitals
    "current_hr", "current_sbp", "current_dbp", "current_temp_c",
    # Symptoms (NASA ExMC clinical presentations)
    "abdominal_pain_severity", "right_lower_quad_tenderness", "nausea_vomiting",
    "flank_pain", "dysuria", "musculoskeletal_pain",
    # Mission Environmental Exposure
    "mission_day", "cum_radiation_mgy",
    # Available Lab Values
    "wbc_count_k", "crp_mg_l", "urine_rbc_positive", "hematocrit_pct"
]

# Cardinal fields required for clinical risk evaluation
CARDINAL_FIELDS = [
    "current_hr", "current_sbp", "current_temp_c",
    "abdominal_pain_severity", "nausea_vomiting", "flank_pain", "dysuria", "musculoskeletal_pain"
]


@dataclass
class AstronautProfile:
    astronaut_id: str
    age: Optional[float] = None
    sex: Optional[str] = None
    prior_missions: Optional[int] = None
    prior_kidney_stones: Optional[int] = None
    prior_appendectomy: Optional[int] = None
    cardiovascular_history: Optional[int] = None
    
    baseline_hr: Optional[float] = None
    baseline_sbp: Optional[float] = None
    baseline_dbp: Optional[float] = None
    baseline_temp_c: Optional[float] = None
    
    current_hr: Optional[float] = None
    current_sbp: Optional[float] = None
    current_dbp: Optional[float] = None
    current_temp_c: Optional[float] = None
    
    abdominal_pain_severity: Optional[float] = None   # 0-4 scale
    right_lower_quad_tenderness: Optional[int] = None # 0 or 1
    nausea_vomiting: Optional[int] = None             # 0 or 1
    flank_pain: Optional[int] = None                  # 0 or 1
    dysuria: Optional[int] = None                     # 0 or 1
    musculoskeletal_pain: Optional[int] = None        # 0 or 1
    
    mission_day: Optional[int] = None
    cum_radiation_mgy: Optional[float] = None
    
    wbc_count_k: Optional[float] = None
    crp_mg_l: Optional[float] = None
    urine_rbc_positive: Optional[int] = None
    hematocrit_pct: Optional[float] = None

    def get_observation_status(self) -> Dict[str, str]:
        """
        Marks each clinical field as OBSERVED or MISSING.
        """
        data = asdict(self)
        status = {}
        for k in CORE_CLINICAL_FIELDS:
            val = data.get(k)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                status[k] = "OBSERVED"
            else:
                status[k] = "MISSING"
        return status

    def compute_data_completeness(self) -> Dict[str, Any]:
        """
        Calculates simple data completeness score:
        - Overall completeness (% of all core fields observed)
        - Cardinal completeness (% of diagnostic decision fields observed)
        """
        obs = self.get_observation_status()
        total_core = len(CORE_CLINICAL_FIELDS)
        obs_core = sum(1 for f in CORE_CLINICAL_FIELDS if obs[f] == "OBSERVED")
        
        total_cardinal = len(CARDINAL_FIELDS)
        obs_cardinal = sum(1 for f in CARDINAL_FIELDS if obs[f] == "OBSERVED")
        
        overall_pct = (obs_core / total_core) * 100.0
        cardinal_pct = (obs_cardinal / total_cardinal) * 100.0

        return {
            "overall_completeness_pct": round(overall_pct, 1),
            "observed_count": obs_core,
            "total_count": total_core,
            "cardinal_completeness_pct": round(cardinal_pct, 1),
            "cardinal_observed": obs_cardinal,
            "cardinal_total": total_cardinal,
            "is_sufficient_for_clinical_inference": cardinal_pct >= 60.0
        }

    def compute_baseline_deltas(self) -> Dict[str, Optional[float]]:
        """
        Computes Δ (Delta) from personal baseline:
        Δ = current_value - baseline_value
        Returns None if either current or baseline is missing.
        """
        deltas = {}
        
        # Delta Heart Rate
        if self.current_hr is not None and self.baseline_hr is not None:
            deltas["delta_hr_bpm"] = round(float(self.current_hr - self.baseline_hr), 1)
        else:
            deltas["delta_hr_bpm"] = None
            
        # Delta Systolic BP
        if self.current_sbp is not None and self.baseline_sbp is not None:
            deltas["delta_sbp_mmhg"] = round(float(self.current_sbp - self.baseline_sbp), 1)
        else:
            deltas["delta_sbp_mmhg"] = None

        # Delta Diastolic BP
        if self.current_dbp is not None and self.baseline_dbp is not None:
            deltas["delta_dbp_mmhg"] = round(float(self.current_dbp - self.baseline_dbp), 1)
        else:
            deltas["delta_dbp_mmhg"] = None

        # Delta Temperature
        if self.current_temp_c is not None and self.baseline_temp_c is not None:
            deltas["delta_temp_c"] = round(float(self.current_temp_c - self.baseline_temp_c), 2)
        else:
            deltas["delta_temp_c"] = None

        return deltas

    def to_feature_vector(self) -> Dict[str, Any]:
        """
        Merges raw observed values, baseline deltas, and completeness metrics
        into a standardized feature dictionary.
        """
        raw = asdict(self)
        deltas = self.compute_baseline_deltas()
        completeness = self.compute_data_completeness()
        
        combined = {**raw, **deltas, **completeness}
        return combined


class AstronautCohortManager:
    """
    Manages spaceflight analog cohorts with strict subject-level train/val/test splits
    to prevent data leakage between longitudinal records of the same astronaut.
    """
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate_synthetic_analog_cohort(
        self,
        n_astronauts: int = 60,
        records_per_astronaut: int = 4
    ) -> pd.DataFrame:
        """
        Generates realistic longitudinal astronaut profiles modeled after
        NASA LSAH and Space Medicine exploration medical cases.
        """
        records = []
        for i in range(n_astronauts):
            astro_id = f"ASTRO-{100 + i:03d}"
            age = int(self.rng.normal(42, 6))
            age = max(29, min(58, age))
            sex = self.rng.choice(["M", "F"], p=[0.65, 0.35])
            prior_missions = int(self.rng.choice([0, 1, 2, 3], p=[0.45, 0.35, 0.15, 0.05]))
            prior_stones = int(self.rng.binomial(1, 0.10))
            prior_app = int(self.rng.binomial(1, 0.12))
            cv_history = int(self.rng.binomial(1, 0.08))

            # Personal baselines
            base_hr = float(np.round(self.rng.normal(64.0, 5.0), 1))
            base_sbp = float(np.round(self.rng.normal(116.0, 6.0), 1))
            base_dbp = float(np.round(self.rng.normal(74.0, 4.5), 1))
            base_temp = float(np.round(self.rng.normal(36.7, 0.15), 2))

            days = sorted(self.rng.choice(np.arange(1, 301), size=records_per_astronaut, replace=False))
            for day in days:
                cum_rad = float(np.round(day * 0.45 * self.rng.uniform(0.9, 1.2), 1))
                
                # Baseline state
                cur_hr = float(np.round(base_hr + self.rng.normal(0, 4.0), 1))
                cur_sbp = float(np.round(base_sbp + self.rng.normal(0, 5.0), 1))
                cur_dbp = float(np.round(base_dbp + self.rng.normal(0, 4.0), 1))
                cur_temp = float(np.round(base_temp + self.rng.normal(0, 0.1), 2))

                # Default asymptomatic symptoms
                abd_pain = float(self.rng.choice([0.0, 0.5, 1.0], p=[0.85, 0.10, 0.05]))
                rlq_tenderness = 0
                nausea = 0
                flank_pain = 0
                dysuria = 0
                msk_pain = int(self.rng.binomial(1, 0.12))

                wbc = float(np.round(self.rng.normal(6.5, 1.0), 1))
                crp = float(np.round(np.clip(self.rng.exponential(1.0), 0.2, 12.0), 1))
                urine_rbc = 0
                hct = float(np.round(self.rng.normal(42.5, 2.0), 1))

                # Inject realistic medical condition presentations:
                # 1. Appendicitis case (early severe RLQ pain, fever, high WBC)
                is_appendicitis = 0
                if prior_app == 0 and self.rng.uniform() < 0.06:
                    is_appendicitis = 1
                    abd_pain = float(self.rng.uniform(2.5, 4.0))
                    rlq_tenderness = 1
                    nausea = int(self.rng.binomial(1, 0.8))
                    cur_temp = float(np.round(cur_temp + self.rng.uniform(0.8, 1.8), 2))
                    cur_hr = float(np.round(cur_hr + self.rng.uniform(15, 30), 1))
                    wbc = float(np.round(wbc + self.rng.uniform(5.0, 10.0), 1))
                    crp = float(np.round(crp + self.rng.uniform(15.0, 45.0), 1))

                # 2. Kidney stone (severe flank pain, hematuria)
                is_kidney_stone = 0
                if is_appendicitis == 0 and self.rng.uniform() < 0.07:
                    is_kidney_stone = 1
                    flank_pain = 1
                    nausea = int(self.rng.binomial(1, 0.6))
                    urine_rbc = 1
                    cur_sbp = float(np.round(cur_sbp + self.rng.uniform(10, 25), 1))
                    cur_hr = float(np.round(cur_hr + self.rng.uniform(10, 20), 1))

                # 3. Gastroenteritis (nausea/vomiting, diffuse abdominal pain, slight fever)
                is_gastroenteritis = 0
                if is_appendicitis == 0 and is_kidney_stone == 0 and self.rng.uniform() < 0.08:
                    is_gastroenteritis = 1
                    nausea = 1
                    abd_pain = float(self.rng.uniform(1.5, 2.8))
                    cur_temp = float(np.round(cur_temp + self.rng.uniform(0.3, 0.9), 2))

                # 4. Musculoskeletal pain (exercise countermeasure strain)
                is_msk = 0
                if is_appendicitis == 0 and is_kidney_stone == 0 and self.rng.uniform() < 0.12:
                    is_msk = 1
                    msk_pain = 1

                # 5. Urinary Tract Infection (dysuria, slight fever, pyuria)
                is_uti = 0
                if is_appendicitis == 0 and is_kidney_stone == 0 and is_gastroenteritis == 0 and self.rng.uniform() < 0.07:
                    is_uti = 1
                    dysuria = 1
                    cur_temp = float(np.round(cur_temp + self.rng.uniform(0.4, 1.1), 2))
                    wbc = float(np.round(wbc + self.rng.uniform(2.0, 5.0), 1))

                # Determine condition label
                if is_appendicitis:
                    condition_label = "appendicitis"
                elif is_kidney_stone:
                    condition_label = "kidney_stone"
                elif is_gastroenteritis:
                    condition_label = "gastroenteritis"
                elif is_msk:
                    condition_label = "musculoskeletal_pain"
                elif is_uti:
                    condition_label = "urinary_tract_infection"
                else:
                    condition_label = "none_healthy"

                rec = {
                    "astronaut_id": astro_id,
                    "sample_id": f"{astro_id}_D{day:03d}",
                    "mission_day": day,
                    "cum_radiation_mgy": cum_rad,
                    "age": age,
                    "sex": sex,
                    "prior_missions": prior_missions,
                    "prior_kidney_stones": prior_stones,
                    "prior_appendectomy": prior_app,
                    "cardiovascular_history": cv_history,
                    "baseline_hr": base_hr,
                    "baseline_sbp": base_sbp,
                    "baseline_dbp": base_dbp,
                    "baseline_temp_c": base_temp,
                    "current_hr": cur_hr,
                    "current_sbp": cur_sbp,
                    "current_dbp": cur_dbp,
                    "current_temp_c": cur_temp,
                    "delta_hr_bpm": float(np.round(cur_hr - base_hr, 1)),
                    "delta_sbp_mmhg": float(np.round(cur_sbp - base_sbp, 1)),
                    "delta_temp_c": float(np.round(cur_temp - base_temp, 2)),
                    "abdominal_pain_severity": abd_pain,
                    "right_lower_quad_tenderness": rlq_tenderness,
                    "nausea_vomiting": nausea,
                    "flank_pain": flank_pain,
                    "dysuria": dysuria,
                    "musculoskeletal_pain": msk_pain,
                    "wbc_count_k": wbc,
                    "crp_mg_l": crp,
                    "urine_rbc_positive": urine_rbc,
                    "hematocrit_pct": hct,
                    "eva_hours": float(np.clip(self.rng.poisson(lam=day * 0.05) * 3.0, 0.0, 45.0)),
                    "snp_oxidative_vulnerability": int(self.rng.binomial(1, 0.20)),
                    "snp_dna_repair_variant": int(self.rng.binomial(1, 0.15)),
                    "fluid_shift_index": float(np.clip(1.5 + self.rng.normal(0, 0.3), 0.5, 3.8)),
                    "lymphocyte_count_k": float(np.clip(2.1 - (cum_rad * 0.005) + self.rng.normal(0, 0.2), 0.6, 3.5)),
                    # AVATAR Organ-chip biological targets
                    "gamma_h2ax_foci": float(np.clip(1.2 + (cum_rad * 0.06) + self.rng.normal(0, 0.3), 0.8, 16.0)),
                    "cell_viability_pct": float(np.clip(96.0 - (cum_rad * 0.10) + self.rng.normal(0, 2.0), 55.0, 99.0)),
                    "ros_relative_level": float(np.clip(1.0 + (cum_rad * 0.015) + self.rng.normal(0, 0.1), 0.9, 4.5)),
                    "differentiation_ratio": float(np.clip(1.4 - (cum_rad * 0.003) + self.rng.normal(0, 0.1), 0.5, 2.0)),
                    "microvascular_leakage": float(np.clip(2.0 + (cum_rad * 0.012) + self.rng.normal(0, 0.2), 1.1, 6.5)),
                    # 12 Target Spaceflight Gene Signatures
                    "CDKN1A": float(np.clip(0.1 + (cum_rad * 0.02) + self.rng.normal(0, 0.2), -0.5, 4.0)),
                    "ATM": float(np.clip(0.05 + (cum_rad * 0.015) + self.rng.normal(0, 0.15), -0.4, 3.0)),
                    "TP53": float(np.clip(0.1 + (cum_rad * 0.012) + self.rng.normal(0, 0.15), -0.3, 2.5)),
                    "BCL2": float(np.clip(-0.05 - (cum_rad * 0.006) + self.rng.normal(0, 0.2), -2.2, 1.0)),
                    "BAX": float(np.clip(0.1 + (cum_rad * 0.01) + self.rng.normal(0, 0.15), -0.5, 2.8)),
                    "GATA1": float(np.clip(-0.1 + self.rng.normal(0, 0.2), -2.5, 1.0)),
                    "SPI1": float(np.clip(0.05 + self.rng.normal(0, 0.15), -1.0, 2.0)),
                    "SOD2": float(np.clip(0.2 + (cum_rad * 0.018) + self.rng.normal(0, 0.2), -0.5, 3.5)),
                    "GPX1": float(np.clip(0.15 + (cum_rad * 0.014) + self.rng.normal(0, 0.2), -0.6, 3.0)),
                    "IL6": float(np.clip(0.1 + (cum_rad * 0.01) + self.rng.normal(0, 0.25), -0.8, 3.8)),
                    "CXCL8": float(np.clip(0.1 + (cum_rad * 0.008) + self.rng.normal(0, 0.2), -0.6, 3.2)),
                    "HMOX1": float(np.clip(0.15 + (cum_rad * 0.016) + self.rng.normal(0, 0.2), -0.5, 3.4)),
                    "condition_label": condition_label,
                    "is_appendicitis": is_appendicitis,
                    "is_kidney_stone": is_kidney_stone,
                    "is_gastroenteritis": is_gastroenteritis,
                    "is_msk": is_msk,
                    "is_uti": is_uti,
                }
                records.append(rec)

        return pd.DataFrame(records)

    def split_by_subject(
        self,
        df: pd.DataFrame,
        train_frac: float = 0.70,
        val_frac: float = 0.15,
        test_frac: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits dataset strictly by unique astronaut_id.
        No astronaut will appear in more than one partition.
        """
        unique_astronauts = list(df["astronaut_id"].unique())
        self.rng.shuffle(unique_astronauts)
        
        n_total = len(unique_astronauts)
        n_train = int(n_total * train_frac)
        n_val = int(n_total * val_frac)

        train_ids = set(unique_astronauts[:n_train])
        val_ids = set(unique_astronauts[n_train:n_train + n_val])
        test_ids = set(unique_astronauts[n_train + n_val:])

        train_df = df[df["astronaut_id"].isin(train_ids)].copy().reset_index(drop=True)
        val_df = df[df["astronaut_id"].isin(val_ids)].copy().reset_index(drop=True)
        test_df = df[df["astronaut_id"].isin(test_ids)].copy().reset_index(drop=True)

        return train_df, val_df, test_df
