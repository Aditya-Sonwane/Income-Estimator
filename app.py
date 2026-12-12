import json

import joblib
import streamlit as st

import train
from src.model import (EDUCATION, MARITAL, METRICS_PATH, MODEL_PATH, MODEL_VERSION, OCCUPATIONS,
                       WORKCLASS, predict_income, risk_band)

st.set_page_config(page_title="Income Estimator", page_icon="💼", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff}
.card.lower{background:linear-gradient(135deg,#475569,#94a3b8)}
.card.moderate{background:linear-gradient(135deg,#1d4ed8,#60a5fa)}
.card.higher{background:linear-gradient(135deg,#047857,#34d399)}
.card .big{font-size:2.6rem;font-weight:700;line-height:1.15}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about a minute)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_info()
stats = info["feature_stats"]

st.title("💼 Income Estimator")
st.write("Enter a person's details to estimate how likely they are to earn more than $50,000 a year.")

with st.form("form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 17, 90, int(stats["age"]["median"]), 1)
    hours = c2.number_input("Work hours per week", 1, 99, int(stats["hours_per_week"]["median"]), 1)
    edu = c1.selectbox("Education", list(EDUCATION), index=8, format_func=EDUCATION.get)
    marital = c2.selectbox("Marital status", MARITAL)
    work = c1.selectbox("Employer type", WORKCLASS)
    occ = c2.selectbox("Occupation", list(OCCUPATIONS), index=0, format_func=OCCUPATIONS.get)
    gain = c1.number_input("Capital gains per year ($)", 0, 100000, 0, 500,
                           help="Profit from selling investments or property. Leave at 0 if none.")
    loss = c2.number_input("Capital losses per year ($)", 0, 5000, 0, 100,
                           help="Losses from selling investments or property. Leave at 0 if none.")
    go = st.form_submit_button("Estimate income", type="primary")

if go:
    p = predict_income(model, {
        "age": age, "education_num": edu, "hours_per_week": hours, "capital_gain": gain,
        "capital_loss": loss, "workclass": work, "marital_status": marital, "occupation": occ})
    band = risk_band(p)
    title, text = {
        "lower": ("Unlikely", "People with this profile rarely earn over $50,000."),
        "moderate": ("Possible", "People with this profile sometimes earn over $50,000."),
        "higher": ("Likely", "People with this profile often earn over $50,000."),
    }[band]
    st.markdown(f'<div class="card {band}"><div class="sub">Earning over $50,000 a year: {title}</div>'
                f'<div class="big">{p * 100:.0f}% chance</div>'
                f'<div class="sub">{text}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<p class="note">Based on {info["rows"]:,} adults from the 1994 US census, when '
                f'{info["rate"] * 100:.0f}% earned over $50,000 (a level worth much more today). '
                f'A statistical estimate about people with similar profiles, not a prediction '
                f'about any one person.</p>', unsafe_allow_html=True)
