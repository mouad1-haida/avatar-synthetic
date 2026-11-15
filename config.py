"""
AVATAR-Synthetic: Mission Configuration and Physiological Constants
Derived from NASA Human Research Program (HRP) Evidence Books,
NASA Life Sciences Data Archive (LSDA), and GeneLab published parameters.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Mission Profile Constants
SPACE_ENV_PROFILES = {
    "LEO_ISS": {
        "name": "Low Earth Orbit (ISS Baseline)",
        "radiation_rate_mgy_day": 0.45,   # ~0.3-0.5 mGy/day
        "microgravity_g": 1e-6,
        "typical_duration_days": 180,
    },
    "LUNAR_GATEWAY": {
        "name": "Cislunar Gateway / Artemis Base",
        "radiation_rate_mgy_day": 1.2,    # Higher galactic cosmic radiation (GCR)
        "microgravity_g": 0.166,           # Lunar surface or halo orbit
        "typical_duration_days": 30,
    },
    "MARS_TRANSIT": {
        "name": "Deep Space Transit (Mars Class)",
        "radiation_rate_mgy_day": 1.8,    # Unshielded GCR + SPE exposure risk
        "microgravity_g": 1e-6,
        "typical_duration_days": 540,
    }
}

# 12 Target Radiation & Microgravity Responsive Genes (NASA GeneLab Analogs)
GENE_SIGNATURES = [
    "CDKN1A",  # p21, cell cycle arrest upon radiation DNA damage
    "ATM",     # Ataxia Telangiectasia Mutated, DSB sensor kinase
    "TP53",    # Master genomic stability guardian
    "BCL2",    # Anti-apoptotic checkpoint regulator
    "BAX",     # Pro-apoptotic effector
    "GATA1",   # Key erythroid / megakaryocyte differentiation factor
    "SPI1",    # PU.1, myeloid lineage commitment factor
    "SOD2",    # Superoxide dismutase 2 (mitochondrial antioxidant response to ROS)
    "GPX1",    # Glutathione peroxidase 1
    "IL6",     # Inflammatory cytokine elevated in spaceflight fluid shifts
    "CXCL8",   # Interleukin-8, microvascular stress marker
    "HMOX1",   # Heme oxygenase 1, oxidative stress response
]

# AVATAR Bone Marrow Organ-on-Chip Target Cellular Phenotypes
ORGAN_CHIP_TARGETS = [
    "gamma_h2ax_foci",        # DNA double-strand breaks per nucleus
    "cell_viability_pct",      # HSPC survival percentage
    "ros_relative_level",     # Reactive oxygen species accumulation (fold-change)
    "differentiation_ratio",  # Erythroid (CFU-E) to Myeloid (CFU-GM) balance
    "microvascular_leakage",  # Chip endothelial barrier permeability index (cm/s x 10^-6)
]

# Clinical Conditions Evaluated by Module D
CLINICAL_CONDITIONS = [
    "orthostatic_intolerance", # Post-reentry / stand-test cardiovascular deconditioning
    "space_motion_sickness",   # Neurovestibular adaptation / sensory conflict
    "decompression_sickness",  # EVA barometric transition microbubble risk
    "ars_prodrome",            # Acute Radiation Syndrome early prodromal response
    "sans_risk",               # Spaceflight-Associated Neuro-ocular Syndrome risk
]

# Clinical Feature Specifications with Normal Earth Ranges
FEATURE_SPECS = {
    # Demographics & Mission
    "age": {"mean": 42.0, "std": 6.5, "min": 28.0, "max": 62.0, "unit": "years"},
    "mission_day": {"mean": 45.0, "std": 35.0, "min": 1.0, "max": 365.0, "unit": "days"},
    "cum_radiation_mgy": {"mean": 38.0, "std": 30.0, "min": 0.5, "max": 250.0, "unit": "mGy"},
    "eva_hours": {"mean": 8.0, "std": 12.0, "min": 0.0, "max": 65.0, "unit": "hours"},
    
    # Vital Signs & Systemic Telemetry
    "systolic_bp": {"mean": 118.0, "std": 11.0, "min": 85.0, "max": 165.0, "unit": "mmHg"},
    "diastolic_bp": {"mean": 76.0, "std": 8.5, "min": 50.0, "max": 105.0, "unit": "mmHg"},
    "heart_rate": {"mean": 68.0, "std": 9.0, "min": 45.0, "max": 125.0, "unit": "bpm"},
    "hrv_rmssd": {"mean": 42.0, "std": 14.0, "min": 12.0, "max": 85.0, "unit": "ms"},
    "spo2_pct": {"mean": 97.8, "std": 1.1, "min": 91.0, "max": 100.0, "unit": "%"},
    "core_temp_c": {"mean": 36.8, "std": 0.35, "min": 35.8, "max": 38.9, "unit": "°C"},
    
    # Subjective & Neurovestibular Symptoms (Scores 0-4)
    "motion_sickness_score": {"mean": 0.8, "std": 1.1, "min": 0.0, "max": 4.0, "unit": "0-4 scale"},
    "vestibular_ataxia_score": {"mean": 0.5, "std": 0.9, "min": 0.0, "max": 4.0, "unit": "0-4 scale"},
    "headache_severity": {"mean": 0.7, "std": 1.0, "min": 0.0, "max": 4.0, "unit": "0-4 scale"},
    "visual_blur_score": {"mean": 0.3, "std": 0.7, "min": 0.0, "max": 4.0, "unit": "0-4 scale"},
    "fatigue_score": {"mean": 1.2, "std": 0.9, "min": 0.0, "max": 4.0, "unit": "0-4 scale"},
    
    # Hematological / Fluid Shift Markers
    "hematocrit_pct": {"mean": 42.5, "std": 3.2, "min": 32.0, "max": 52.0, "unit": "%"},
    "platelet_count_k": {"mean": 240.0, "std": 45.0, "min": 110.0, "max": 390.0, "unit": "10^3/uL"},
    "lymphocyte_count_k": {"mean": 1.9, "std": 0.5, "min": 0.6, "max": 3.8, "unit": "10^3/uL"},
    "fluid_shift_index": {"mean": 1.8, "std": 0.8, "min": 0.0, "max": 4.0, "unit": "index"},
}

# Clinical Evidence Requirements for Model Abstention Rule
MANDATORY_EVIDENCE_REQUIREMENTS = {
    "orthostatic_intolerance": ["systolic_bp", "diastolic_bp", "heart_rate"],
    "space_motion_sickness": ["motion_sickness_score", "vestibular_ataxia_score", "mission_day"],
    "decompression_sickness": ["eva_hours", "mission_day"],
    "ars_prodrome": ["cum_radiation_mgy", "lymphocyte_count_k"],
    "sans_risk": ["visual_blur_score", "mission_day", "fluid_shift_index"],
}

# FastMCD / Mahalanobis OOD Chi-Square Critical Value (p=0.99)
OOD_MAHALANOBIS_QUANTILE = 0.99
# Abstention Confidence Margin: If max class probability < 0.60, mark as borderline uncertainty
ABSTAIN_PROB_THRESHOLD = 0.58
