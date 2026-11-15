# AVATAR-Synthetic: 3-Minute Hackathon Pitch & Demo Script

**Project:** AVATAR-Synthetic — AI-Powered Personalized Space Medicine Under Data Scarcity  
**Target:** 48-Hour Hackathon Jury & NASA Aerospace Medicine Reviewers  
**Platform URL:** `http://localhost:8505` (or Streamlit Community Cloud)

---

## ⏱️ Minute 0:00 - 1:00 | The Space Medicine Challenge & Astronaut Digital Twin (Module A)

> **"Judges, when astronauts travel beyond low Earth orbit to Mars or the Lunar Gateway, there is no hospital, no CT scanner, and up to a 44-minute round-trip communication delay with Earth. When an astronaut falls ill, data is scarce, noisy, and high-stakes."**

### Visual Action on Dashboard:
1. Click **🟢 Nominal Cruise** on the Quick Scenario Bar.
2. Direct attention to **Tab 1: Astronaut Telemetry & Evidence Matrix**.
3. Point to the **Personal Baseline vs. Current In-Flight Telemetry** metric cards and explain:
   - *"Notice how we track deltas relative to the astronaut's individual pre-flight baseline ($\Delta\text{HR}$, $\Delta\text{SBP}$, $\Delta\text{Temp}$), not just generic population averages."*
   - *"The system tracks field-level observation bitmasks: distinguishing what is actually measured from what is missing."*
4. Point to the **Evidence Completeness Gauge** (100% nominal) and the **Multimodal Physiological Radar Fingerprint**:
   - *"The radar chart overlays their real-time telemetry against spaceflight reference baselines in real time."*

---

## ⏱️ Minute 1:00 - 2:00 | Generative C-VAE Imputation & Organ-Chip Biological Twin (Modules B & C)

> **"Medical tests fail or run out of reagents. Traditional clinical AI breaks down with missing values or naively replaces them with column means. AVATAR-Synthetic uses Conditional Variational Autoencoders (C-VAE)."**

### Visual Action on Dashboard:
1. Switch to **Tab 2: Generative VAE Imputation & Scenarios**.
   - Show the **Patient Reconstructed Profile Table**:
     - *"Telemetry observations are strictly preserved, while unobserved values are reconstructed using our C-VAE and clearly labeled as `SYNTHETIC`."*
   - Show the **Imputation Performance Benchmark Chart**:
     - *"Across 10%, 30%, and 50% missingness sweeps on held-out test data, our C-VAE achieves an MAE of 2.15 compared to 4.22 for standard mean imputation — a >40% error reduction."*
   - Highlight the **2D Biological Latent Space Projection**:
     - *"Here is the astronaut's digital twin projected onto the cohort manifold."*
2. Switch to **Tab 3: AVATAR Organ-Chip Biological Engine**.
   - Show the 4 cellular phenotype cards:
     - *"Inspired by NASA's AVATAR bone marrow organ-on-a-chip study, we computationally predict micro-scale cellular responses to radiation and microgravity: DNA double-strand breaks ($\gamma$-H2AX foci), HSPC stem cell viability, reactive oxygen species (ROS), and microvascular leakage — each with rigorous 95% confidence intervals."*
   - Show the **Radiobiological Survival Curve** and **12-Gene Transcriptomic Response**:
     - *"We enforce our core scientific boundary principle: Organ-chip data reflects cellular mechanistic kinetics; it does not diagnose unrelated clinical conditions."*

---

## ⏱️ Minute 2:00 - 3:00 | Clinical Risk Engine, Safety Abstention & NASA Flight Rules (Modules D & E)

> **"Now, let's look at clinical risk. Unlike unconstrained LLMs that hallucinate diagnoses and drug dosages, our engine uses calibrated clinical classifiers, Mahalanobis out-of-distribution detection, and hard-coded NASA flight rules."**

### Visual Action on Dashboard:
1. Click **🚨 Acute Appendicitis** on the Quick Scenario Bar.
2. Switch to **Tab 4: Clinical Risk Engine & Abstention**:
   - Show **Appendicitis: HIGH RISK (80.8%)**:
     - *"The calibrated model detects high risk driven by right lower quadrant tenderness and elevated CRP, visualized in our SHAP feature attribution waterfall."*
3. Switch to **Tab 5: CDSS Flight Rules Debrief & Protocols**:
   - Show the triggered **NASA ExMC Acute Appendicitis Protocol**:
     - *"The system activates the official NASA Exploration Medical Capability (ExMC) clinical pathway: NPO bowel rest, serial abdominal exams, empiric IV antimicrobial regimens, and flight surgeon escalation triggers."*
4. Click **🟣 Data Scarcity (<60%)** on the Quick Scenario Bar:
   - Return to Tab 4:
     - *"Look what happens when critical diagnostic vitals are missing. The engine does NOT guess. It displays `ABSTAINED_INSUFFICIENT_DATA`: Cardinal evidence is below the 60% flight safety floor."*
5. Click **📄 Export Printable Flight Surgeon Brief**:
   - *"Finally, the system generates an executive Flight Surgeon clinical brief for ground medical operations."*

---

## 🏁 Closing 15 Seconds:

> **"AVATAR-Synthetic bridges the gap between deep-space data scarcity and life-or-death clinical decisions. It combines generative AI, biological organ-chip digital twins, explainability, and safety abstention guardrails to protect human life beyond Earth. Thank you."**
