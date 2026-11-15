# AVATAR-Synthetic: AI-Powered Personalized Space Medicine Under Data Scarcity

**Inspired by NASA's AVATAR (Autologous Variants for Astronaut Tissue Analog Research) Bone Marrow Organ-on-a-Chip Investigation**

---

## 1. Executive Summary

During long-duration deep-space exploration (Artemis Lunar Base, Mars Transit), crew health faces compounded physiological stress: chronic galactic cosmic radiation (GCR), intermittent solar particle events (SPE), fluid shifts in microgravity, and cardiovascular deconditioning. With Earth communication latencies up to 22 minutes each way, autonomous clinical decision support is essential.

**AVATAR-Synthetic** bridges the gap between in vitro tissue analog biology (bone marrow organ-on-chip) and macro-scale astronaut clinical risk stratification under severe telemetry scarcity.

---

## 2. Decoupled Dual-Engine Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│ MODULE A: Astronaut Digital Health Profile (Observation & Missingness) │
├────────────────────────────────────────────────────────────────────────┤
│ • Demographics, baseline vitals, flight timeline, cum. radiation (mGy) │
│ • Missingness bitmask M ∈ {0, 1}^D explicitly tracking observed data   │
└───────────────────┬────────────────────────────────┬───────────────────┘
                    │                                │
                    ▼                                ▼
┌───────────────────────────────────────┐ ┌──────────────────────────────┐
│ MODULE B: Generative AI & Imputation  │ │ MODULE C: AVATAR Bio Engine  │
├───────────────────────────────────────┤ ├──────────────────────────────┤
│ • Conditional VAE (C-VAE)             │ │ In Vitro Organ-on-Chip Model │
│ • MICE / Iterative Random Forest      │ │ • DNA Damage (γ-H2AX foci)   │
│ • KNN baseline                        │ │ • Apoptosis & Stem Viability │
│ • Distance to Closest Real Rec (DCR)  │ │ • Gene Imputation (CDKN1A)   │
│ • Downstream predictive utility test  │ │ • Monte Carlo Epistemic UQ   │
└───────────────────┬───────────────────┘ └──────────────┬───────────────┘
                    │                                    │
                    │      Biological Prior              │
                    └───────────────┬────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ MODULE D: Clinical Risk Prediction Engine                              │
├────────────────────────────────────────────────────────────────────────┤
│ • Out-of-Distribution (OOD) Screening (Ledoit-Wolf Mahalanobis Dist)  │
│ • Calibrated Multi-Condition Classifiers (Orthostatic, SMS, ARS, SANS) │
│ • Abstention Guardrail: Model refuses to guess under sparse data       │
│ • Transparent Feature Attributions (Local Shapley impacts)            │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ MODULE E: Evidence-Based Clinical Decision Support (CDSS)              │
├────────────────────────────────────────────────────────────────────────┤
│ • Flight Surgeon Guidance grounded in NASA HRP Clinical Protocols      │
│ • Cross-Check of Contraindications, Multi-Agent Interactions & Alerts  │
│ • Zero hallucination / Zero autonomous prescription guardrail          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Modules

### Module A — Astronaut Digital Health Profile
- Longitudinal tracking across mission timeline (days 1 to 600).
- Demographics, baseline vitals, and genetic markers (`ATM`, `SOD2` variants).
- **Explicit Observation Mask**: Bitmask tracking whether each parameter is genuinely observed or missing.

### Module B — Generative AI & Synthetic Data
- **Conditional VAE (C-VAE)**: Vectorized neural generative engine with analytical ELBO loss (reconstruction loss + $\beta \cdot \mathcal{D}_{\text{KL}}$) conditioned on mission duration and radiation dose.
- **Comparative Benchmarks**: Evaluated against MICE (IterativeImputer) and KNNImputer across missingness sweeps (10%, 25%, 50%, 75%).
- **Privacy Audit**: Distance to Closest Real Record (DCR) calculation to rule out training data memorization (empirical 5th percentile check).

### Module C — AVATAR-inspired Biological Prediction
- Emulates bone marrow microvascular chip responses to radiation and microgravity.
- Estimates double-strand breaks ($\gamma$-H2AX foci per nucleus), hematopoietic stem/progenitor cell (HSPC) viability, intracellular ROS, and differentiation ratio.
- Reconstructs missing spaceflight gene expression signatures (`CDKN1A/p21`, `ATM`, `TP53`, `BCL2`, `GATA1`, `SOD2`) with 95% confidence intervals.
- **Scientific Guardrail**: Organ-chip data are tissue-level in vitro metrics and are never used as solitary diagnoses of systemic disease.

### Module D — Medical Prediction Engine
- Macro-scale clinical risk engine evaluating:
  1. **Space Motion Sickness (SMS)**
  2. **Orthostatic Intolerance (OI)**
  3. **Decompression Sickness (DCS)**
  4. **Acute Radiation Syndrome (ARS) Prodrome**
  5. **Spaceflight-Associated Neuro-ocular Syndrome (SANS) Risk**
- **Ledoit-Wolf Regularized Mahalanobis Distance**: Out-of-Distribution (OOD) screening with critical $\chi^2_{p, 0.99}$ threshold.
- **Model Abstention Policy**: Refuses to output risk probabilities if cardinal evidence is missing or if input is OOD.

### Module E — Evidence-Based Decision Support (CDSS)
- Grounded in NASA Human Research Program (HRP) Evidence Books and ISS Flight Rules (Section 14).
- Provides non-pharmacologic countermeasures, serial monitoring directives, medication reference with black-box contraindications and sedation alerts.
- **Safety Mandate**: Strictly non-prescriptive; human Flight Surgeon retains authoritative oversight.

---

## 4. Benchmark Quantitative Results

From automated experiments (`run_experiments.py` on 200 spaceflight analog records with subject-level holdout):

| Experiment | Metric | Baseline / Comparison | AVATAR-Synthetic Result |
| :--- | :--- | :--- | :--- |
| **Missing Imputation (25% Missing)** | MAE | Mean Imputer: 4.115 | **C-VAE: 2.096** / KNN: 1.821 |
| **Missing Imputation (50% Missing)** | MAE | Mean Imputer: 4.152 | **C-VAE: 2.755** / KNN: 1.678 |
| **Downstream Orthostatic Intolerance** | Held-out ROC-AUC | Original Data: 0.529 | **Augmented Model: 0.621** |
| **Downstream ARS Prodrome** | Held-out ROC-AUC | Original Data: 1.000 | **Augmented Model: 1.000 (ECE: 0.065)** |
| **OOD Anomaly Detection** | True Rejection Rate | N/A | **100.0% Rejection** |
| **Missing Cardinal Evidence** | Rejection Rate | N/A | **100.0% Abstention** |
| **Privacy Audit (DCR)** | Mean Standardized Dist | Memorization Threshold: < 0.1 | **2.815 (Memorization Risk: LOW)** |
| **Biological Plausibility** | Physiological Rule Pass | Threshold: > 95% | **99.2% Pass Rate** |

---

## 5. Quickstart & Verification

```bash
# 1. Run full unit & integration test suite
python3 -m unittest avatar_synthetic/tests/test_pipeline.py

# 2. Re-run quantitative benchmark suite
python3 -m avatar_synthetic.evaluation.run_experiments

# 3. Launch the Aerospace Medical Dashboard
streamlit run avatar_synthetic/app.py
```
