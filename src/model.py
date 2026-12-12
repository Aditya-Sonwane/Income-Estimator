from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "adult_income.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

NUMERIC = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss"]
CATEGORICAL = ["workclass", "marital_status", "occupation"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "income_over_50k"

# Risk-style bands on the estimated probability (about 25% of people in the data earn over $50K).
LOW_CUT, HIGH_CUT = 0.15, 0.50

EDUCATION = {1: "Preschool", 2: "1st – 4th grade", 3: "5th – 6th grade", 4: "7th – 8th grade",
             5: "9th grade", 6: "10th grade", 7: "11th grade", 8: "12th grade, no diploma",
             9: "High-school graduate", 10: "Some college", 11: "Associate degree (vocational)",
             12: "Associate degree (academic)", 13: "Bachelor's degree", 14: "Master's degree",
             15: "Professional school degree", 16: "Doctorate"}
OCCUPATIONS = {"Adm-clerical": "Administrative / clerical", "Craft-repair": "Craft / repair",
               "Exec-managerial": "Executive / manager", "Farming-fishing": "Farming / fishing",
               "Handlers-cleaners": "Handler / cleaner", "Machine-op-inspct": "Machine operator / inspector",
               "Other-service": "Other service", "Priv-house-serv": "Private household service",
               "Prof-specialty": "Professional specialty", "Protective-serv": "Protective service",
               "Sales": "Sales", "Tech-support": "Tech support", "Transport-moving": "Transport / moving"}
WORKCLASS = ["Private", "Self-employed", "Government"]
MARITAL = ["Never married", "Married", "Divorced", "Separated", "Widowed"]


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def build_model(**params):
    """A single decision tree. Left unrestricted it memorises its training data, so depth and
    leaf size are limited (see train.py)."""
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                             remainder="passthrough")
    return Pipeline([("prep", prep),
                     ("tree", DecisionTreeClassifier(random_state=42, **params))])


def risk_band(p):
    return "lower" if p < LOW_CUT else "higher" if p >= HIGH_CUT else "moderate"


def predict_income(model, person):
    return float(model.predict_proba(pd.DataFrame([person])[FEATURES])[0, 1])
