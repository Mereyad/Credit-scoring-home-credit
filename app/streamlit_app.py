"""Small demo: enter an applicant's data, get a PD, a decision and the main reasons.

Run from the repo root:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.business import break_even_pd
from src.clean import clean
from src.features import build_features

MODEL_PATH = ROOT / "models" / "lightgbm.txt"
CUTOFF = 0.16
GAIN, LOSS = 100, 500


@st.cache_resource
def load_model():
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    return booster, shap.TreeExplainer(booster)


def prepare(raw: dict, columns: list[str]) -> pd.DataFrame:
    df = build_features(clean(pd.DataFrame([raw])))
    return df[columns]


st.set_page_config(page_title="Credit scoring demo", layout="centered")
st.title("Credit scoring demo")
st.write("Enter the applicant's data. The model estimates the probability of a 90+ day delinquency "
         f"within two years and approves the application if it's below {CUTOFF:.0%}.")

booster, explainer = load_model()
columns = booster.feature_name()

with st.form("applicant"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 100, 40)
    income_known = c2.checkbox("Income is known", value=True)
    monthly_income = c2.number_input("Monthly income", 0, 1_000_000, 5000, step=500, disabled=not income_known)
    dependents = c1.number_input("Number of dependents", 0, 20, 0)
    utilization = c1.slider("Credit card utilization (balance / limit)", 0.0, 1.5, 0.3, 0.01)
    if income_known:
        debt_ratio = c2.slider("Debt payments / income", 0.0, 3.0, 0.35, 0.01)
    else:
        debt_ratio = c2.number_input("Monthly debt payments", 0, 100_000, 1000, step=100)
    open_lines = c1.number_input("Open credit lines and loans", 0, 60, 8)
    real_estate = c2.number_input("Real estate loans", 0, 30, 1)
    st.markdown("**Late payments in the last two years**")
    l1, l2, l3 = st.columns(3)
    late_30 = l1.number_input("30-59 days", 0, 20, 0)
    late_60 = l2.number_input("60-89 days", 0, 20, 0)
    late_90 = l3.number_input("90+ days", 0, 20, 0)
    submitted = st.form_submit_button("Score applicant")

if submitted:
    raw = {
        "age": age, "monthly_income": monthly_income if income_known else np.nan,
        "dependents": dependents, "revolving_utilization": utilization, "debt_ratio": debt_ratio,
        "open_credit_lines": open_lines, "real_estate_loans": real_estate,
        "late_30_59": late_30, "late_60_89": late_60, "late_90": late_90,
    }
    X = prepare(raw, columns)
    pd_ = float(booster.predict(X)[0])
    expected_profit = (1 - pd_) * GAIN - pd_ * LOSS

    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of default", f"{pd_:.1%}")
    m2.metric("Decision", "Approve" if pd_ < CUTOFF else "Reject")
    m3.metric("Expected profit per loan", f"{expected_profit:+.0f}")
    st.caption(f"Assumes a repaid loan earns {GAIN} and a default costs {LOSS}, "
               f"so lending pays off below a PD of {break_even_pd(GAIN, LOSS):.1%}.")

    sv = explainer(X)
    contrib = pd.Series(sv.values[0], index=columns)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(top.index, top.values, color=["#f47230" if v > 0 else "#257de0" for v in top.values], height=0.6)
    ax.axvline(0, color="#8a8a8a", lw=1)
    ax.set_xlabel("contribution to risk (log-odds)")
    ax.set_title("Main reasons")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Orange bars push the risk up, blue bars push it down.")
