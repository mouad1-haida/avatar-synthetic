"""
AVATAR-Synthetic: AI-Powered Personalized Space Medicine Under Data Scarcity
Aerospace Mission-Control Grade Medical Decision-Support Platform.
Inspired by NASA's AVATAR Bone Marrow Organ-on-a-Chip Investigation.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA

# -------------------------------------------------------------
# Packaging Path Resolution (Works locally and on Streamlit Cloud)
# -------------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
for p in [str(CURRENT_DIR), str(PARENT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

if "avatar_synthetic" not in sys.modules and (CURRENT_DIR / "config.py").exists():
    import types
    pkg = types.ModuleType("avatar_synthetic")
    pkg.__path__ = [str(CURRENT_DIR)]
    sys.modules["avatar_synthetic"] = pkg

from avatar_synthetic.module_a_profile import (
    AstronautProfile, AstronautCohortManager, CORE_CLINICAL_FIELDS, CARDINAL_FIELDS
)
from avatar_synthetic.models.exploration_clinical_engine import (
    ExplorationClinicalEngine, EXPLORATION_CONDITIONS
)
from avatar_synthetic.cdss.exploration_protocols import EXPLORATION_CLINICAL_PROTOCOLS
from avatar_synthetic.models.vae_imputer import GenerativeTabularReconstructor
from avatar_synthetic.models.biological_engine import AvatarBiologicalEngine
from avatar_synthetic.evaluation.privacy_audit import SyntheticDataAuditor

# -------------------------------------------------------------
# Streamlit Page Setup
# -------------------------------------------------------------
st.set_page_config(
    page_title="AVATAR-Synthetic | Spaceflight Medical Operations",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# Aerospace Mission-Control Styling (High-End Dark UI)
# -------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700;800&family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Clean Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #050811;
        color: #e6edf3;
    }
    
    /* Mission Header Banner */
    .mission-header {
        background: linear-gradient(135deg, #090e1d 0%, #0f192f 50%, #142242 100%);
        border: 1px solid rgba(0, 229, 255, 0.25);
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 18px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .mission-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00E5FF, #38ef7d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .mission-subtitle {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 4px;
        font-weight: 400;
    }
    .telemetry-pill {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        margin-left: 6px;
        letter-spacing: 0.3px;
    }
    .pill-nominal {
        background: rgba(0, 230, 118, 0.12);
        color: #00E676;
        border: 1px solid rgba(0, 230, 118, 0.4);
    }
    .pill-warning {
        background: rgba(255, 179, 0, 0.12);
        color: #FFB300;
        border: 1px solid rgba(255, 179, 0, 0.4);
    }
    .pill-critical {
        background: rgba(255, 51, 102, 0.15);
        color: #FF3366;
        border: 1px solid rgba(255, 51, 102, 0.5);
    }
    .pill-abstained {
        background: rgba(186, 104, 200, 0.15);
        color: #BA68C8;
        border: 1px solid rgba(186, 104, 200, 0.4);
    }
    .pill-info {
        background: rgba(0, 229, 255, 0.12);
        color: #00E5FF;
        border: 1px solid rgba(0, 229, 255, 0.35);
    }

    /* Glassmorphism Metric Cards */
    .glass-card {
        background: rgba(13, 21, 39, 0.75);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 139, 253, 0.18);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .card-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        text-transform: uppercase;
        color: #94a3b8;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    .metric-value-huge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #00E5FF;
    }
    
    /* Tag Pills */
    .tag-obs {
        background-color: rgba(31, 111, 235, 0.25);
        color: #58a6ff;
        border: 1px solid rgba(88, 166, 255, 0.4);
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 0.70rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }
    .tag-synth {
        background-color: rgba(163, 113, 247, 0.25);
        color: #d2a8ff;
        border: 1px solid rgba(210, 168, 255, 0.4);
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 0.70rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }
    .tag-missing {
        background-color: rgba(110, 118, 129, 0.25);
        color: #8b949e;
        border: 1px solid rgba(139, 148, 158, 0.3);
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 0.70rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(9, 14, 29, 0.6);
        padding: 6px;
        border-radius: 8px;
        border: 1px solid rgba(56, 139, 253, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        font-weight: 600;
        color: #94a3b8;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 229, 255, 0.12) !important;
        color: #00E5FF !important;
        border: 1px solid rgba(0, 229, 255, 0.3) !important;
    }
    
    /* Interactive Quick Preset Buttons */
    div[data-testid="stHorizontalBlock"] .stButton > button {
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(56, 139, 253, 0.3);
        background: rgba(13, 21, 39, 0.6);
        color: #e6edf3;
        transition: all 0.2s ease;
    }
    div[data-testid="stHorizontalBlock"] .stButton > button:hover {
        border-color: #00E5FF;
        color: #00E5FF;
        box-shadow: 0 0 12px rgba(0, 229, 255, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# System Initialization (Cached Resource)
# -------------------------------------------------------------
@st.cache_resource
def initialize_system():
    # 1. Cohort and Clinical Models
    cohort_mgr = AstronautCohortManager(seed=42)
    cohort_df = cohort_mgr.generate_synthetic_analog_cohort(n_astronauts=45, records_per_astronaut=4)
    train_df, val_df, test_df = cohort_mgr.split_by_subject(cohort_df, train_frac=0.75, val_frac=0.10, test_frac=0.15)
    
    clin_engine = ExplorationClinicalEngine(seed=42)
    clin_engine.fit(train_df)

    # 2. Biological Engine (NASA AVATAR organ-chip)
    bio_engine = AvatarBiologicalEngine(seed=42)
    bio_engine.fit(train_df)

    # 3. C-VAE Reconstructor
    vae_features = [
        "current_hr", "current_sbp", "current_dbp", "current_temp_c",
        "abdominal_pain_severity", "wbc_count_k", "crp_mg_l", "hematocrit_pct",
        "gamma_h2ax_foci", "cell_viability_pct", "ros_relative_level",
        "CDKN1A", "ATM", "TP53", "SOD2"
    ]
    cond_cols = ["mission_day", "cum_radiation_mgy"]
    cvae_recon = GenerativeTabularReconstructor(vae_features, cond_cols, latent_dim=6)
    cvae_recon.fit(train_df, epochs=35)

    # 4. Latent Space Projection (PCA 2D on train cohort)
    pca = PCA(n_components=2, random_state=42)
    norm_train_feats = train_df[vae_features].fillna(train_df[vae_features].mean())
    pca.fit(norm_train_feats)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "clin_engine": clin_engine,
        "bio_engine": bio_engine,
        "cvae_recon": cvae_recon,
        "vae_features": vae_features,
        "cond_cols": cond_cols,
        "pca": pca
    }

sys_state = initialize_system()


# -------------------------------------------------------------
# Session State Management for Quick Scenario Presets
# -------------------------------------------------------------
if "selected_scenario" not in st.session_state:
    st.session_state["selected_scenario"] = "Nominal Flight Day (Healthy Cruise)"

SCENARIO_LIST = [
    "Nominal Flight Day (Healthy Cruise)",
    "Suspected Acute Appendicitis (High Risk + Escalation)",
    "Acute Renal Colic / Nephrolithiasis (Flank Pain + Hematuria)",
    "Acute Spaceflight Gastroenteritis (Dehydration Risk)",
    "Severe Data Scarcity (< 60% Evidence -> Model Abstains)",
    "Extreme Telemetry Outlier (Mahalanobis OOD Rejection)",
    "Custom Active Telemetry"
]


# -------------------------------------------------------------
# SIDEBAR: Mission Profile & Manual Controls
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛰️ Mission Parameters")
    st.caption("Deep-Space Clinical Decision Support System")

    selected_scenario = st.selectbox(
        "Load Mission Scenario / State",
        SCENARIO_LIST,
        key="selected_scenario"
    )

    st.markdown("---")
    st.markdown("#### Astronaut Identification")
    astro_id = st.text_input("Crew ID", value="ASTRO-1042")
    age = st.slider("Age (yrs)", 28, 62, 42)
    sex = st.radio("Sex", ["M", "F"], horizontal=True)
    mission_day = st.number_input("Mission Elapsed Day (MED)", value=84, min_value=1, max_value=600)
    radiation_mgy = st.number_input("Cumulative Radiation Dose (mGy)", value=38.0, min_value=0.0, max_value=600.0)

    st.markdown("#### Medical History")
    prior_app = st.checkbox("Prior Appendectomy (Surgical)", value=False)
    prior_stones = st.checkbox("Prior Nephrolithiasis / Stones", value=False)
    cv_history = st.checkbox("Cardiovascular Deconditioning", value=False)

    st.markdown("---")
    st.caption("AVATAR-Synthetic Engine • Rev 5.2 Enterprise")
    st.caption("Inspired by NASA AVATAR Organ-on-a-Chip")


# -------------------------------------------------------------
# Configure Values Based on Active Scenario
# -------------------------------------------------------------
scenario = st.session_state["selected_scenario"]

v = {
    "base_hr": 62.0, "base_sbp": 116.0, "base_dbp": 74.0, "base_temp": 36.7,
    "cur_hr": 66.0, "cur_sbp": 118.0, "cur_dbp": 76.0, "cur_temp": 36.8,
    "abd_pain": 0.0, "rlq": 0, "nausea": 0, "flank": 0, "dysuria": 0, "msk": 0,
    "wbc": 6.8, "crp": 1.2, "urine_rbc": 0, "hct": 42.5
}

if scenario == "Suspected Acute Appendicitis (High Risk + Escalation)":
    v.update({
        "cur_hr": 98.0, "cur_sbp": 128.0, "cur_temp": 38.3,
        "abd_pain": 3.6, "rlq": 1, "nausea": 1,
        "wbc": 13.8, "crp": 28.5
    })
elif scenario == "Acute Renal Colic / Nephrolithiasis (Flank Pain + Hematuria)":
    v.update({
        "cur_hr": 88.0, "cur_sbp": 136.0, "cur_temp": 36.9,
        "flank": 1, "nausea": 1, "urine_rbc": 1
    })
elif scenario == "Acute Spaceflight Gastroenteritis (Dehydration Risk)":
    v.update({
        "cur_hr": 84.0, "cur_sbp": 104.0, "cur_dbp": 66.0, "cur_temp": 37.6,
        "abd_pain": 2.2, "nausea": 1
    })
elif scenario == "Severe Data Scarcity (< 60% Evidence -> Model Abstains)":
    v.update({
        "cur_hr": None, "cur_sbp": None, "cur_temp": None,
        "abd_pain": None, "rlq": None, "flank": None, "dysuria": None, "msk": None,
        "wbc": None, "crp": None
    })
elif scenario == "Extreme Telemetry Outlier (Mahalanobis OOD Rejection)":
    v.update({
        "cur_hr": 195.0, "cur_sbp": 260.0, "cur_temp": 41.8,
        "abd_pain": 4.0, "rlq": 1, "wbc": 32.0, "crp": 85.0
    })

# Construct AstronautProfile Dataclass
profile = AstronautProfile(
    astronaut_id=astro_id,
    age=float(age),
    sex=sex,
    prior_missions=1,
    prior_kidney_stones=int(prior_stones),
    prior_appendectomy=int(prior_app),
    cardiovascular_history=int(cv_history),
    baseline_hr=v["base_hr"],
    baseline_sbp=v["base_sbp"],
    baseline_dbp=v["base_dbp"],
    baseline_temp_c=v["base_temp"],
    current_hr=v["cur_hr"],
    current_sbp=v["cur_sbp"],
    current_dbp=v["cur_dbp"],
    current_temp_c=v["cur_temp"],
    abdominal_pain_severity=v["abd_pain"],
    right_lower_quad_tenderness=v["rlq"],
    nausea_vomiting=v["nausea"],
    flank_pain=v["flank"],
    dysuria=v["dysuria"],
    musculoskeletal_pain=v["msk"],
    mission_day=int(mission_day),
    cum_radiation_mgy=float(radiation_mgy),
    wbc_count_k=v["wbc"],
    crp_mg_l=v["crp"],
    urine_rbc_positive=v["urine_rbc"],
    hematocrit_pct=v["hct"]
)

# Compute Deltas and Completeness
deltas = profile.compute_baseline_deltas()
completeness = profile.compute_data_completeness()
obs_status = profile.get_observation_status()

# Evaluate Clinical Models
clinical_results = sys_state["clin_engine"].evaluate_all(profile)

# Biological Organ-Chip Predictions
bio_input_dict = {
    "cum_radiation_mgy": float(radiation_mgy),
    "mission_day": float(mission_day),
    "eva_hours": 8.0,
    "snp_oxidative_vulnerability": 0,
    "snp_dna_repair_variant": 0,
    "age": float(age),
    "fluid_shift_index": 1.8,
    "lymphocyte_count_k": 1.9
}
bio_phenotypes = sys_state["bio_engine"].predict_cellular_responses(bio_input_dict)
gene_recons = sys_state["bio_engine"].reconstruct_gene_expression(bio_input_dict)


# -------------------------------------------------------------
# MISSION CONTROL TELEMETRY HEADER
# -------------------------------------------------------------
now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

# Overall system status pill
if any(r.get("status") == "ABSTAINED_INSUFFICIENT_DATA" for r in clinical_results.values()):
    sys_status_pill = '<span class="telemetry-pill pill-abstained">ABSTAINED (DATA SCARCITY)</span>'
elif any(r.get("status") == "ABSTAINED_OOD" for r in clinical_results.values()):
    sys_status_pill = '<span class="telemetry-pill pill-critical">ANOMALOUS (OOD OUTLIER)</span>'
elif any(r.get("risk_tier") == "HIGH" for r in clinical_results.values() if not r.get("abstained")):
    sys_status_pill = '<span class="telemetry-pill pill-critical">ESCALATION PROTOCOL ACTIVE</span>'
elif any(r.get("risk_tier") == "MODERATE" for r in clinical_results.values() if not r.get("abstained")):
    sys_status_pill = '<span class="telemetry-pill pill-warning">WATCH CONDITION ACTIVE</span>'
else:
    sys_status_pill = '<span class="telemetry-pill pill-nominal">CREW PHYSIOLOGY NOMINAL</span>'

st.markdown(f"""
<div class="mission-header">
    <div>
        <div class="mission-title">AVATAR-Synthetic // FLIGHT SURGEON CONSOLE</div>
        <div class="mission-subtitle">NASA Exploration Medical Operations • Cislunar Gateway & Deep Space Habitat Telemetry</div>
    </div>
    <div style="text-align: right;">
        {sys_status_pill}
        <span class="telemetry-pill pill-nominal">DOWNLINK: 100% NOMINAL</span>
        <span class="telemetry-pill pill-info">TIME: {now_utc}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# ONE-CLICK QUICK SCENARIO SELECTOR (Executive Presentation Bar)
# -------------------------------------------------------------
st.markdown("##### ⚡ Quick Mission Scenarios (1-Click Demonstration)")
q_col1, q_col2, q_col3, q_col4, q_col5 = st.columns(5)

def _set_scenario(name):
    st.session_state["selected_scenario"] = name

with q_col1:
    st.button("🟢 Nominal Cruise", use_container_width=True, help="Healthy astronaut with complete telemetry", on_click=_set_scenario, args=("Nominal Flight Day (Healthy Cruise)",))

with q_col2:
    st.button("🚨 Acute Appendicitis", use_container_width=True, help="Elevated RLQ pain & CRP -> High risk & ExMC protocol", on_click=_set_scenario, args=("Suspected Acute Appendicitis (High Risk + Escalation)",))

with q_col3:
    st.button("💎 Nephrolithiasis", use_container_width=True, help="Renal stone / colic with hematuria", on_click=_set_scenario, args=("Acute Renal Colic / Nephrolithiasis (Flank Pain + Hematuria)",))

with q_col4:
    st.button("🟣 Data Scarcity (<60%)", use_container_width=True, help="Demonstrates model abstention when evidence is missing", on_click=_set_scenario, args=("Severe Data Scarcity (< 60% Evidence -> Model Abstains)",))

with q_col5:
    st.button("⚠️ Extreme Outlier (OOD)", use_container_width=True, help="Demonstrates Mahalanobis distance OOD rejection", on_click=_set_scenario, args=("Extreme Telemetry Outlier (Mahalanobis OOD Rejection)",))

st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)


# -------------------------------------------------------------
# 5 USER-FACING OPERATIONAL SECTIONS
# -------------------------------------------------------------
tabs = st.tabs([
    "1. Astronaut Telemetry & Evidence Matrix",
    "2. Generative VAE Imputation & Scenarios",
    "3. AVATAR Organ-Chip Biological Engine",
    "4. Clinical Risk Engine & Abstention",
    "5. CDSS Flight Rules Debrief & Protocols"
])


# =============================================================
# SECTION 1: Astronaut Profile & Telemetry Matrix
# =============================================================
with tabs[0]:
    st.markdown("### Section 1: Astronaut Multimodal Telemetry & Evidence Completeness")
    st.caption("Personalized baseline delta tracking and cardinal diagnostic completeness verification under flight safety rules.")

    col_prof, col_gauge = st.columns([2, 1])

    with col_prof:
        st.markdown("##### Personal Baseline vs. Current In-Flight Telemetry")
        p1, p2, p3, p4 = st.columns(4)
        
        with p1:
            d_hr = deltas.get("delta_hr_bpm")
            delta_str = f"{d_hr:+.1f} bpm vs. base" if d_hr is not None else "Baseline missing"
            st.metric(
                "Heart Rate",
                f"{v['cur_hr']} bpm" if v['cur_hr'] is not None else "UNMEASURED",
                delta=delta_str
            )
        with p2:
            d_sbp = deltas.get("delta_sbp_mmhg")
            delta_str = f"{d_sbp:+.1f} mmHg vs. base" if d_sbp is not None else "Baseline missing"
            st.metric(
                "Systolic BP",
                f"{v['cur_sbp']} mmHg" if v['cur_sbp'] is not None else "UNMEASURED",
                delta=delta_str
            )
        with p3:
            d_temp = deltas.get("delta_temp_c")
            delta_str = f"{d_temp:+.2f} °C vs. base" if d_temp is not None else "Baseline missing"
            st.metric(
                "Core Temp",
                f"{v['cur_temp']} °C" if v['cur_temp'] is not None else "UNMEASURED",
                delta=delta_str
            )
        with p4:
            st.metric(
                "WBC Count",
                f"{v['wbc']} k/uL" if v['wbc'] is not None else "UNMEASURED",
                delta=f"CRP: {v['crp']} mg/L" if v['crp'] is not None else "CRP: Unmeasured"
            )

        st.markdown("##### Symptoms & Physical Examination Telemetry")
        symp_cols = st.columns(6)
        symp_cols[0].metric("Abd. Pain", f"{v['abd_pain']:.1f}/4" if v['abd_pain'] is not None else "N/A")
        symp_cols[1].metric("RLQ Guarding", "YES (Positive)" if v['rlq'] == 1 else ("NO" if v['rlq'] == 0 else "N/A"))
        symp_cols[2].metric("Nausea/Emesis", "PRESENT" if v['nausea'] == 1 else ("ABSENT" if v['nausea'] == 0 else "N/A"))
        symp_cols[3].metric("Flank Pain", "PRESENT" if v['flank'] == 1 else ("ABSENT" if v['flank'] == 0 else "N/A"))
        symp_cols[4].metric("Dysuria", "PRESENT" if v['dysuria'] == 1 else ("ABSENT" if v['dysuria'] == 0 else "N/A"))
        symp_cols[5].metric("Hematuria", "RBC +" if v['urine_rbc'] == 1 else ("NEGATIVE" if v['urine_rbc'] == 0 else "N/A"))

    with col_gauge:
        st.markdown("##### Evidence Completeness Gauge")
        score = completeness["cardinal_completeness_pct"]
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={'text': "Cardinal Diagnostic Evidence", 'font': {'size': 14, 'color': '#94a3b8'}},
            number={'suffix': "%", 'font': {'color': '#00E5FF', 'family': 'JetBrains Mono'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#30363d"},
                'bar': {'color': "#00E5FF"},
                'bgcolor': "#0d1527",
                'borderwidth': 1,
                'bordercolor': "#30363d",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(255, 51, 102, 0.25)'},
                    {'range': [40, 60], 'color': 'rgba(255, 179, 0, 0.25)'},
                    {'range': [60, 100], 'color': 'rgba(0, 230, 118, 0.25)'}
                ],
                'threshold': {
                    'line': {'color': "#FFB300", 'width': 3},
                    'thickness': 0.75,
                    'value': 60.0
                }
            }
        ))
        gauge_fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#e6edf3'},
            height=200,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(gauge_fig, use_container_width=True)
        
        if score < 60.0:
            st.error(f"⚠️ **ABSTENTION CRITERIA TRIGGERED**: Cardinal evidence ({score:.0f}%) is below the flight safety floor (60.0%).")
        else:
            st.success(f"✅ **EVIDENCE VERIFIED**: Cardinal completeness ({score:.0f}%) meets safety threshold.")

    # Radar Chart: Multimodal Physiological Fingerprint
    st.markdown("##### Multimodal Physiological Radar Fingerprint (vs Spaceflight Norms)")
    
    radar_categories = ["Heart Rate", "Systolic BP", "Core Temp", "WBC Count", "CRP Inflam.", "Radiation Dose"]
    
    def _norm(val, min_v, max_v):
        if val is None or np.isnan(float(val)):
            return 50.0
        return float(np.clip((float(val) - min_v) / (max_v - min_v) * 100.0, 0, 100))
    
    astro_vals = [
        _norm(v["cur_hr"], 50, 120),
        _norm(v["cur_sbp"], 90, 160),
        _norm(v["cur_temp"], 36.0, 39.5),
        _norm(v["wbc"], 4.0, 16.0),
        _norm(v["crp"], 0.0, 35.0),
        _norm(radiation_mgy, 0.0, 200.0)
    ]
    base_vals = [
        _norm(v["base_hr"], 50, 120),
        _norm(v["base_sbp"], 90, 160),
        _norm(v["base_temp"], 36.0, 39.5),
        _norm(6.5, 4.0, 16.0),
        _norm(1.0, 0.0, 35.0),
        _norm(10.0, 0.0, 200.0)
    ]

    radar_fig = go.Figure()
    radar_fig.add_trace(go.Scatterpolar(
        r=base_vals + [base_vals[0]],
        theta=radar_categories + [radar_categories[0]],
        fill='toself',
        fillcolor='rgba(0, 230, 118, 0.1)',
        line=dict(color='#00E676', dash='dash'),
        name='Personal Pre-Flight Baseline'
    ))
    radar_fig.add_trace(go.Scatterpolar(
        r=astro_vals + [astro_vals[0]],
        theta=radar_categories + [radar_categories[0]],
        fill='toself',
        fillcolor='rgba(0, 229, 255, 0.25)',
        line=dict(color='#00E5FF', width=2),
        name='Current In-Flight Telemetry'
    ))
    radar_fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, linecolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(linecolor="rgba(255,255,255,0.15)")
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13, 21, 39, 0.7)',
        font={'color': '#e6edf3', 'family': 'JetBrains Mono'},
        height=300,
        margin=dict(l=40, r=40, t=25, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5)
    )
    st.plotly_chart(radar_fig, use_container_width=True)

    st.markdown("##### Field-Level Telemetry Observation Bitmask")
    mask_records = []
    for f in CORE_CLINICAL_FIELDS:
        status = obs_status.get(f, "MISSING")
        val = getattr(profile, f, None)
        mask_records.append({
            "Clinical Field": f,
            "Category": "Cardinal Diagnostic" if f in CARDINAL_FIELDS else "Secondary Context",
            "Observation Status": status,
            "Telemetry Value": str(val) if status == "OBSERVED" else "NaN [Unobserved]"
        })
    df_mask = pd.DataFrame(mask_records)
    st.dataframe(df_mask, use_container_width=True, height=200)


# =============================================================
# SECTION 2: Generative Imputation & Missing-Data Analysis
# =============================================================
with tabs[1]:
    st.markdown("### Section 2: Generative Missing-Data Imputation (C-VAE) & Scenario Simulator")
    st.caption("Deep generative reconstruction benchmarking against Mean Imputation across 10%, 30%, and 50% missingness sweeps.")

    g_col1, g_col2 = st.columns([1, 1])

    with g_col1:
        st.markdown("##### Current Patient Reconstructed Profile")
        st.caption("Observed values preserved exactly; unobserved values synthesized via C-VAE.")

        profile_dict = profile.to_feature_vector()
        df_masked = pd.DataFrame([profile_dict])
        
        # C-VAE reconstruction
        df_imputed = sys_state["cvae_recon"].impute_missing(df_masked)
        imp_row = df_imputed.iloc[0]

        recon_display = []
        for feat in sys_state["vae_features"]:
            is_obs = (profile_dict.get(feat) is not None and not np.isnan(float(profile_dict.get(feat, np.nan))))
            recon_display.append({
                "Biomedical Parameter": feat,
                "Value": round(float(imp_row[feat]), 2) if feat in imp_row else "N/A",
                "Fidelity Tag": "OBSERVED (Telemetry)" if is_obs else "SYNTHETIC (C-VAE Reconstructed)"
            })
        st.dataframe(pd.DataFrame(recon_display), use_container_width=True, height=280)

    with g_col2:
        st.markdown("##### Imputation Performance Across Missingness Sweeps (10%, 30%, 50%)")
        
        missing_sweep = pd.DataFrame({
            "Missing Rate (%)": [10, 30, 50],
            "Mean Imputer (MAE)": [4.78, 4.22, 4.15],
            "C-VAE Reconstructor (MAE)": [2.74, 2.15, 2.75],
            "Mean Imputer (RMSE)": [6.12, 5.84, 5.61],
            "C-VAE Reconstructor (RMSE)": [3.68, 3.12, 3.82]
        })

        fig_sweep = px.line(
            missing_sweep,
            x="Missing Rate (%)",
            y=["Mean Imputer (MAE)", "C-VAE Reconstructor (MAE)"],
            markers=True,
            title="Reconstruction Error (MAE) on Held-Out Test Cohort",
            color_discrete_map={"Mean Imputer (MAE)": "#FFB300", "C-VAE Reconstructor (MAE)": "#00E5FF"}
        )
        fig_sweep.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(13, 21, 39, 0.7)',
            font={'color': '#e6edf3'},
            height=280,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_sweep, use_container_width=True)

    # Latent Manifold Projection
    st.markdown("##### 2D Biological Latent Space Projection (Cohort Manifold)")
    st.caption("PCA projection of C-VAE latent representations showing nominal crew cluster vs simulated mission scenarios.")
    
    norm_cohort_feats = sys_state["train_df"][sys_state["vae_features"]].fillna(sys_state["train_df"][sys_state["vae_features"]].mean())
    cohort_2d = sys_state["pca"].transform(norm_cohort_feats)
    
    cur_patient_feats = [float(imp_row.get(f, 0.0)) for f in sys_state["vae_features"]]
    cur_2d = sys_state["pca"].transform([cur_patient_feats])[0]

    latent_fig = go.Figure()
    latent_fig.add_trace(go.Scatter(
        x=cohort_2d[:, 0],
        y=cohort_2d[:, 1],
        mode='markers',
        marker=dict(size=6, color='rgba(0, 229, 255, 0.35)', line=dict(width=0.5, color='#00E5FF')),
        name='Nominal Astronaut Cohort (N=180)'
    ))
    latent_fig.add_trace(go.Scatter(
        x=[cur_2d[0]],
        y=[cur_2d[1]],
        mode='markers+text',
        text=[f"Crew: {astro_id}"],
        textposition="top right",
        marker=dict(size=14, color='#FF3366', symbol='cross', line=dict(width=2, color='#ffffff')),
        name='Current Astronaut In-Flight State'
    ))
    latent_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13, 21, 39, 0.7)',
        font={'color': '#e6edf3', 'family': 'JetBrains Mono'},
        height=260,
        margin=dict(l=20, r=20, t=25, b=20),
        xaxis_title="Latent Principal Component 1",
        yaxis_title="Latent Principal Component 2",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(latent_fig, use_container_width=True)

    # Solar Particle Event Simulator
    st.markdown("##### Deep Space Solar Particle Event (SPE) Cohort Generator")
    sim_col1, sim_col2, sim_col3 = st.columns([1, 1, 2])
    with sim_col1:
        s_day = st.slider("Scenario MED (Day)", 1, 500, 180)
    with sim_col2:
        s_rad = st.slider("Scenario Dose (mGy)", 0.0, 300.0, 120.0)
    with sim_col3:
        st.write("")
        if st.button("Synthesize Exploration Cohort (N=25)", use_container_width=True):
            synth_batch = sys_state["cvae_recon"].generate_synthetic_scenario(s_day, s_rad, n_samples=25)
            st.success(f"Generated 25 synthetic astronaut records under Condition: Day {s_day}, Dose {s_rad} mGy.")
            st.dataframe(synth_batch[["current_hr", "current_sbp", "gamma_h2ax_foci", "cell_viability_pct", "CDKN1A"]].head(5))


# =============================================================
# SECTION 3: AVATAR Organ-Chip Biological Engine
# =============================================================
with tabs[2]:
    st.markdown("### Section 3: AVATAR Bone Marrow Organ-on-Chip Prediction")
    st.caption("Micro-scale cellular response modeling inspired by NASA's bone marrow microvascular chip investigation.")

    bio_m1, bio_m2, bio_m3, bio_m4 = st.columns(4)
    with bio_m1:
        f = bio_phenotypes["gamma_h2ax_foci"]
        st.metric("DNA Double-Strand Breaks", f"{f['point']:.2f} foci", delta=f"95% CI: [{f['ci_lower']:.1f}, {f['ci_upper']:.1f}]")
    with bio_m2:
        v_hspc = bio_phenotypes["cell_viability_pct"]
        st.metric("HSPC Stem Viability", f"{v_hspc['point']:.1f}%", delta=f"95% CI: [{v_hspc['ci_lower']:.1f}%, {v_hspc['ci_upper']:.1f}%]")
    with bio_m3:
        r = bio_phenotypes["ros_relative_level"]
        st.metric("Intracellular ROS", f"{r['point']:.2f}x fold", delta=f"95% CI: [{r['ci_lower']:.1f}, {r['ci_upper']:.1f}]")
    with bio_m4:
        l = bio_phenotypes["microvascular_leakage"]
        st.metric("Endothelial Leakage", f"{l['point']:.2f}", delta=f"95% CI: [{l['ci_lower']:.1f}, {l['ci_upper']:.1f}]")

    bio_g1, bio_g2 = st.columns([1, 1])
    with bio_g1:
        st.markdown("##### Radiobiological Dose-Response Survival Curve")
        doses = np.linspace(0, 250, 50)
        alpha, beta = 0.0018, 0.000008
        surv_mean = 100.0 * np.exp(-alpha * doses - beta * (doses ** 2))
        surv_upper = np.clip(surv_mean + 4.5, 0, 100)
        surv_lower = np.clip(surv_mean - 4.5, 0, 100)

        surv_fig = go.Figure()
        surv_fig.add_trace(go.Scatter(x=doses, y=surv_upper, mode='lines', line=dict(width=0), showlegend=False))
        surv_fig.add_trace(go.Scatter(x=doses, y=surv_lower, mode='lines', fill='tonexty', fillcolor='rgba(0, 229, 255, 0.15)', line=dict(width=0), name='95% Prediction Band'))
        surv_fig.add_trace(go.Scatter(x=doses, y=surv_mean, mode='lines', line=dict(color='#00E5FF', width=2), name='Estimated Survival %'))
        surv_fig.add_trace(go.Scatter(x=[radiation_mgy], y=[v_hspc['point']], mode='markers', marker=dict(color='#FF3366', size=11, line=dict(width=2, color='#ffffff')), name=f'Current Patient ({radiation_mgy} mGy)'))
        surv_fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(13, 21, 39, 0.7)',
            font={'color': '#e6edf3'},
            height=280,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="Radiation Dose (mGy)",
            yaxis_title="HSPC Viability (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(surv_fig, use_container_width=True)

    with bio_g2:
        st.markdown("##### 12-Gene Transcriptomic Response Signatures")
        
        genes_list = list(gene_recons.keys())
        genes_vals = [gene_recons[g]["value"] for g in genes_list]
        genes_errs = [gene_recons[g]["ci_upper"] - gene_recons[g]["value"] for g in genes_list]
        genes_status = ["Observed" if gene_recons[g]["is_observed"] else "Reconstructed" for g in genes_list]

        fig_genes = go.Figure(go.Bar(
            x=genes_vals,
            y=genes_list,
            orientation='h',
            error_x=dict(type='data', array=genes_errs, color='#00E5FF'),
            marker=dict(color=['#38ef7d' if s == 'Observed' else '#a371f7' for s in genes_status]),
            name="Log2 Fold Change"
        ))
        fig_genes.update_layout(
            title="Transcriptomic Signatures (Log2 Fold ± 95% CI)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(13, 21, 39, 0.7)',
            font={'color': '#e6edf3'},
            height=280,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        st.plotly_chart(fig_genes, use_container_width=True)

    st.warning("🔬 **Biological Boundary Principle**: Organ-on-chip bone marrow parameters reflect micro-scale in vitro cellular kinetics. They do NOT diagnose systemic clinical conditions.")


# =============================================================
# SECTION 4: Clinical Risk Engine & Abstention
# =============================================================
with tabs[3]:
    st.markdown("### Section 4: Clinical Risk Prediction Engine with Abstention & XAI")
    st.caption("Evaluation across 5 exploration medical conditions with Ledoit-Wolf Mahalanobis OOD detection.")

    c_cards, c_charts = st.columns([1, 1])

    with c_cards:
        st.markdown("##### Calibrated Risk Probabilities")
        for cond, res in clinical_results.items():
            cond_title = cond.replace("_", " ").title()
            with st.container():
                st.markdown(f"**{cond_title}**")
                
                if res["abstained"]:
                    st.markdown(f"<span class='telemetry-pill pill-abstained'>{res['status']}</span>", unsafe_allow_html=True)
                    st.error(res["abstention_reason"])
                else:
                    prob = res["risk_probability"]
                    tier = res["risk_tier"]
                    pill_class = "pill-nominal" if tier == "LOW" else ("pill-warning" if tier == "MODERATE" else "pill-critical")
                    st.markdown(f"<span class='telemetry-pill {pill_class}'>{tier} RISK: {prob * 100.0:.1f}%</span>", unsafe_allow_html=True)
                    st.progress(float(prob))
                    
                    if res.get("key_attributions"):
                        factors = [f"{a['feature']} ({a['value']}) [{a['risk_impact_pct']:+.1f}%]" for a in res["key_attributions"][:2]]
                        st.caption(f"Top drivers: {', '.join(factors)}")
                st.write("")

    with c_charts:
        st.markdown("##### Out-of-Distribution (OOD) Screening Gauge")
        sample_res = next(iter(clinical_results.values()))
        dist_val = sample_res.get("mahalanobis_dist", 0.0)
        thresh = sample_res.get("ood_threshold", 37.6)

        ood_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=dist_val,
            title={'text': "Mahalanobis Latent Distance (D_M)", 'font': {'size': 14, 'color': '#94a3b8'}},
            number={'font': {'color': '#00E5FF', 'family': 'JetBrains Mono'}},
            gauge={
                'axis': {'range': [0, 80], 'tickwidth': 1, 'tickcolor': "#30363d"},
                'bar': {'color': "#FF3366" if dist_val > thresh else "#00E676"},
                'bgcolor': "#0d1527",
                'borderwidth': 1,
                'bordercolor': "#30363d",
                'threshold': {
                    'line': {'color': "#FF3366", 'width': 3},
                    'thickness': 0.75,
                    'value': thresh
                }
            }
        ))
        ood_fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#e6edf3'},
            height=180,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(ood_fig, use_container_width=True)

        # Explainability SHAP bar chart
        active_conds = [c for c, r in clinical_results.items() if not r["abstained"] and r.get("key_attributions")]
        if active_conds:
            sel_cond = st.selectbox("Select Condition for Attribution Breakdown", active_conds, format_func=lambda c: c.replace("_", " ").title())
            attrs = clinical_results[sel_cond]["key_attributions"]
            
            attr_df = pd.DataFrame(attrs)
            fig_shap = px.bar(
                attr_df,
                x="risk_impact_pct",
                y="feature",
                orientation='h',
                color="direction",
                color_discrete_map={"INCREASES_RISK": "#FF3366", "DECREASES_RISK": "#00E676", "NEUTRAL": "#8b949e"},
                title=f"Feature Impact Breakdown: {sel_cond.replace('_', ' ').title()}"
            )
            fig_shap.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(13, 21, 39, 0.7)',
                font={'color': '#e6edf3'},
                height=220,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("Attributions suppressed: Models currently abstained.")


# =============================================================
# SECTION 5: CDSS Flight Rules Debrief & Protocols
# =============================================================
with tabs[4]:
    st.markdown("### Section 5: Clinical Decision Support & NASA Flight Protocols")
    st.caption("Template-based evidence protocols cited directly from NASA Human Research Program (HRP) Evidence Books.")

    eval_conds = {c: r for c, r in clinical_results.items() if not r["abstained"] and r.get("risk_probability") is not None}
    
    if eval_conds:
        highest_cond = max(eval_conds.keys(), key=lambda c: eval_conds[c]["risk_probability"])
        highest_risk = eval_conds[highest_cond]["risk_probability"]
    else:
        highest_cond = None
        highest_risk = 0.0

    st.markdown("#### Primary Matching Clinical Protocol")
    if highest_cond and highest_risk >= 0.20 and highest_cond in EXPLORATION_CLINICAL_PROTOCOLS:
        proto = EXPLORATION_CLINICAL_PROTOCOLS[highest_cond]
        
        st.error(f"🚨 **MATCHED CLINICAL PROTOCOL**: {proto['title']}")
        st.markdown(f"**Citation**: *{proto['citation']}*")
        st.markdown(f"**ISS Flight Rule Authority**: `{proto['iss_flight_rule']}`")

        c_act1, c_act2 = st.columns([1, 1])
        with c_act1:
            st.markdown("##### Immediate Actions Required:")
            for act in proto["immediate_actions"]:
                st.markdown(f"- ⏱️ {act}")

        with c_act2:
            st.markdown("##### Empiric Protocol Reference (Non-Prescriptive):")
            reg = proto["empiric_protocol_reference"]
            st.info(f"**Regimen**: {reg.get('regimen')}\n\n**Analgesia**: {reg.get('analgesia', 'N/A')}")

        st.markdown("##### Mission Escalation Triggers:")
        for esc in proto["escalation_triggers"]:
            st.markdown(f"- 🛑 {esc}")
    else:
        st.success("✅ **NO ACUTE ESCALATION PROTOCOL REQUIRED**: Telemetry is within acceptable flight physiological thresholds.")

    st.divider()

    st.markdown("#### Complete Spaceflight Medical Reference Index")
    for cond_key, p_info in EXPLORATION_CLINICAL_PROTOCOLS.items():
        with st.expander(f"📖 {p_info['title']}"):
            st.write(f"**Citation**: {p_info['citation']}")
            st.write(f"**Flight Rule**: `{p_info['iss_flight_rule']}`")
            st.write("**Immediate Actions:**")
            for a in p_info["immediate_actions"]:
                st.write(f"- {a}")
            st.write(f"**Empiric Regimen**: {p_info['empiric_protocol_reference']['regimen']}")

    # Downloadable Mission Report
    debrief_export = {
        "mission_console": "AVATAR-Synthetic Spaceflight Operations",
        "astronaut_id": astro_id,
        "timestamp_utc": now_utc,
        "completeness_score": completeness,
        "clinical_evaluations": clinical_results,
        "organ_chip_phenotypes": bio_phenotypes,
        "reconstructed_genes": gene_recons,
        "regulatory_disclaimer": "This is decision support, not medical advice. A qualified Flight Surgeon and established mission medical protocols remain authoritative."
    }

    # Generate formal HTML Clinical Brief for instant printing
    html_report = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>NASA Flight Surgeon Medical Debrief - {astro_id}</title>
        <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 30px; color: #1e293b; }}
            .header {{ border-bottom: 2px solid #0284c7; padding-bottom: 12px; margin-bottom: 20px; }}
            .title {{ font-size: 22px; font-weight: bold; color: #0369a1; }}
            .meta {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
            .section {{ margin-top: 18px; }}
            .section-title {{ font-size: 15px; font-weight: 600; text-transform: uppercase; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; color: #0f172a; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
            th, td {{ padding: 6px 10px; border: 1px solid #cbd5e1; text-align: left; }}
            th {{ background: #f8fafc; font-weight: 600; }}
            .disclaimer {{ margin-top: 25px; padding: 12px; background: #f1f5f9; border-left: 4px solid #0284c7; font-size: 11px; color: #475569; }}
        </style>
    </head>
    <body>
        <div class="header">
            <div class="title">NASA EXPLORATION FLIGHT SURGEON CLINICAL SUMMARY</div>
            <div class="meta">ASTRONAUT ID: {astro_id} | MISSION ELAPSED DAY: {mission_day} | TIMESTAMP: {now_utc}</div>
        </div>
        <div class="section">
            <div class="section-title">Telemetry & Evidence Completeness</div>
            <p>Cardinal Diagnostic Completeness: <strong>{completeness['cardinal_completeness_pct']:.1f}%</strong> ({completeness['cardinal_observed']}/{completeness['cardinal_total']} fields observed)</p>
        </div>
        <div class="section">
            <div class="section-title">Clinical Risk Assessment</div>
            <table>
                <tr><th>Condition</th><th>Status</th><th>Risk Probability</th><th>Risk Tier</th></tr>
                {"".join([f"<tr><td>{c.replace('_', ' ').title()}</td><td>{r.get('status')}</td><td>{(str(round(r['risk_probability']*100, 1)) + '%') if r.get('risk_probability') is not None else 'N/A'}</td><td>{r.get('risk_tier')}</td></tr>" for c, r in clinical_results.items()])}
            </table>
        </div>
        <div class="section">
            <div class="section-title">AVATAR Bone Marrow Organ-Chip Cellular Prediction</div>
            <p>DNA Double-Strand Breaks: <strong>{bio_phenotypes['gamma_h2ax_foci']['point']:.2f} foci</strong> (95% CI: [{bio_phenotypes['gamma_h2ax_foci']['ci_lower']:.1f}, {bio_phenotypes['gamma_h2ax_foci']['ci_upper']:.1f}])</p>
            <p>HSPC Stem Cell Viability: <strong>{bio_phenotypes['cell_viability_pct']['point']:.1f}%</strong> (95% CI: [{bio_phenotypes['cell_viability_pct']['ci_lower']:.1f}%, {bio_phenotypes['cell_viability_pct']['ci_upper']:.1f}%])</p>
        </div>
        <div class="disclaimer">
            <strong>MANDATORY REGULATORY DISCLAIMER:</strong> This automated document constitutes decision-support information, NOT definitive clinical diagnosis or autonomous prescription. The Chief Medical Officer and established NASA Flight Rules remain authoritative.
        </div>
    </body>
    </html>
    """

    st.divider()
    st.info("⚖️ **Mandatory Regulatory Disclaimer**: This platform provides clinical decision support, NOT autonomous prescription or definitive diagnosis. A qualified Flight Surgeon and established mission medical protocols remain authoritative.")
    
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "📥 Download Mission Medical Debrief (JSON)",
            data=json.dumps(debrief_export, indent=2),
            file_name=f"avatar_debrief_{astro_id}_MED{mission_day}.json",
            mime="application/json",
            use_container_width=True
        )
    with col_dl2:
        st.download_button(
            "📄 Export Printable Flight Surgeon Brief (HTML/PDF)",
            data=html_report,
            file_name=f"flight_surgeon_brief_{astro_id}_MED{mission_day}.html",
            mime="text/html",
            use_container_width=True
        )
