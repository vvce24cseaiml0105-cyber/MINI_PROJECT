"""
Page 11: About the Project for XAI-IDS.
Comprehensive academic overview, research methodology, workflow diagrams, limitations, and SDG alignments.
"""

import streamlit as st

from src.ui_helpers import apply_theme, render_header
from src.config import PALETTE, ERS_FORMULA_VERSION, ERS_DEFINITION_TITLE

st.set_page_config(page_title="About Project | XAI-IDS", page_icon="ℹ️", layout="wide")
apply_theme()
render_header("Academic Research Background & Methodological Overview")

st.markdown("### 🎓 Academic Mini-Project Overview")

st.markdown(
    f"""
    <div class="xai-card">
        <div class="xai-card-title">PROJECT TITLE</div>
        <div style="font-size: 1.15rem; font-weight: 600; color: {PALETTE['text_primary']}; margin-bottom: 0.5rem;">
            Evaluating Explanation Robustness of XGBoost-Based Network Intrusion Detection Under Prediction-Preserving Feature Perturbations
        </div>
        <div style="font-size: 0.9rem; color: {PALETTE['accent_cyan']};">
            <b>Short Name:</b> XAI-IDS &bull; <b>Academic Focus:</b> Explainable AI, Cyber-Defense, Explanation Stability Evaluation
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Core Sections in Clean Layout
c1, c2 = st.columns(2)

with c1:
    st.markdown("#### 1. Problem Statement")
    st.markdown(
        """
        Machine learning models deployed for Network Intrusion Detection Systems (NIDS) are frequently evaluated 
        solely on classification accuracy, precision, and recall. 
        
        However, **high classification accuracy does not guarantee that the model's explanations are robust or stable**.
        When network traffic experiences subtle, realistic feature variations (such as altered port numbers or flag counts), 
        the model may continue to predict the same classification output while its SHAP feature attributions fluctuate wildly.
        This explanation instability creates mistrust in security operations centres (SOCs).
        """
    )

    st.markdown("#### 2. Motivation & Research Gap")
    st.markdown(
        """
        - **Existing Research Gap:** Prior literature predominantly measures classification resilience against adversarial evasion attacks (attacks that change the prediction from Attack to Benign). Very little work evaluates **explanation fragility under prediction-preserving perturbations** where the classification remains invariant.
        - **Security Operator Trust:** Cyber analysts rely on explanations to prioritize incident responses. If an explanation flips attribution weights while the prediction remains unchanged, security analysts cannot rely on explanation-guided triage.
        """
    )

with c2:
    st.markdown("#### 3. Research Objectives")
    st.markdown(
        """
        1. **Preprocess CICIDS2017:** Eliminate data leakage identifiers (IPs, timestamps) and duplicate feature columns.
        2. **Train XGBoost Classifier:** Establish high baseline binary detection performance.
        3. **Compute SHAP Explanations:** Extract tree-based local feature attributions targeting the intrusion class.
        4. **Generate Constrained Perturbations:** Enforce valid network domain semantics (ports in 0-65535, non-negative packet counts, binary flags).
        5. **Verify Prediction Preservation:** Isolate perturbations that preserve the model's original predicted class.
        6. **Quantify Explanation Stability:** Compute the **Explanation Robustness Score (ERS)**.
        7. **Statistical Testing:** Assess significance via Mann-Whitney U, Wilcoxon Signed-Rank, and Cliff's delta.
        """
    )

st.markdown("---")

# Visual Workflow Diagram
st.markdown("### 🔄 Proposed 10-Stage Scientific Workflow")

workflow_steps = [
    ("CICIDS2017 Dataset", "Ingest raw PCAP-derived flow captures"),
    ("Data Preprocessing", "Remove leakage identifiers, handle infinities & duplicate features"),
    ("XGBoost Classifier", "Train fixed supervised tree ensemble on 80% split"),
    ("SHAP TreeExplainer", "Extract baseline local margin attributions"),
    ("Constrained Perturbations", "Sample observed domain values under strict protocol"),
    ("Prediction Preservation", "Filter candidates where model prediction remains unchanged"),
    ("ERS Calculation", "Compute normalised symmetric L1 explanation similarity"),
    ("Feature & Attack Analysis", "Evaluate FTP-Patator, SSH-Patator, ports, and TCP flags"),
    ("Statistical Testing", "Evaluate distribution differences with Cliff's delta and Holm correction"),
    ("Research Reporting", "Export reproducible audit archives in PDF, JSON, and CSV"),
]

cols = st.columns(5)
for idx, (title, desc) in enumerate(workflow_steps[:5]):
    with cols[idx]:
        st.markdown(
            f"""
            <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; border-radius:6px; padding:10px; height:120px;">
                <div style="color:{PALETTE['accent_cyan']}; font-weight:600; font-size:0.85rem;">Step {idx+1}: {title}</div>
                <div style="color:{PALETTE['text_muted']}; font-size:0.75rem; margin-top:4px;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

cols2 = st.columns(5)
for idx, (title, desc) in enumerate(workflow_steps[5:], start=5):
    with cols2[idx - 5]:
        st.markdown(
            f"""
            <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; border-radius:6px; padding:10px; height:120px;">
                <div style="color:{PALETTE['accent_blue']}; font-weight:600; font-size:0.85rem;">Step {idx+1}: {title}</div>
                <div style="color:{PALETTE['text_muted']}; font-size:0.75rem; margin-top:4px;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")

# Limitations and Sustainable Development Goals
c_lim, c_sdg = st.columns(2)

with c_lim:
    st.markdown("#### ⚠️ Academic Research Limitations")
    st.markdown(
        """
        - **Not a Causal Proof:** SHAP explains the tree model's associative mechanics; it does not represent ground-truth physical causal packet laws.
        - **Correlated Feature Manifolds:** While individual values respect observed training bounds, combinations of perturbed features may reside slightly outside natural joint packet distributions.
        - **Operational Metric Definition:** ERS is the prototype's operational candidate metric and must be interpreted within this declared mathematical scope.
        - **No Retraining During Testing:** The XGBoost model remains strictly static throughout perturbation evaluation.
        """
    )

with c_sdg:
    st.markdown("#### 🌍 Alignment with UN Sustainable Development Goals")
    st.markdown(
        f"""
        <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; padding:14px; border-radius:8px; margin-bottom:12px;">
            <div style="color:{PALETTE['accent_cyan']}; font-weight:700; font-size:0.95rem;">
                SDG 9: Industry, Innovation and Infrastructure
            </div>
            <p style="font-size:0.85rem; color:{PALETTE['text_secondary']}; margin:4px 0 0 0;">
                Target 9.1 & 9.5: Fosters resilient, trustworthy digital infrastructure by ensuring that machine learning systems defending critical cyber-networks are transparent, stable, and systematically verified against explanation fragility.
            </p>
        </div>
        <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; padding:14px; border-radius:8px;">
            <div style="color:{PALETTE['accent_blue']}; font-weight:700; font-size:0.95rem;">
                SDG 16: Peace, Justice and Strong Institutions
            </div>
            <p style="font-size:0.85rem; color:{PALETTE['text_secondary']}; margin:4px 0 0 0;">
                Target 16.6: Promotes accountable, transparent public and private institutional cyber-defense operations through explainable, auditable artificial intelligence algorithms.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
