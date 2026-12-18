"""
Shared data loading and preprocessing for the CVD Risk Level project.

Everyone (Rana, Umul, Wasi) imports from this file, so we all use
exactly the same cleaning. Do not change the lists below without
telling the group.

Use it like this (inside a notebook in the notebooks/ folder):

    import sys
    sys.path.append("..")
    from src.preprocess import load_data, get_split, get_preprocessor
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The dataset file is always found from the project folder,
# so this works from any notebook.
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "CVD_Dataset.csv"

# The answer we want to predict
TARGET = "CVD Risk Level"

# 9 number inputs
NUMERIC_FEATURES = [
    "Age",
    "Weight (kg)",
    "Height (cm)",
    "Abdominal Circumference (cm)",
    "Systolic BP",
    "Diastolic BP",
    "Total Cholesterol (mg/dL)",
    "HDL (mg/dL)",
    "Fasting Blood Sugar (mg/dL)",
]

# 5 text inputs
CATEGORICAL_FEATURES = [
    "Sex",
    "Smoking Status",
    "Diabetes Status",
    "Physical Activity Level",
    "Family History of CVD",
]

# All 14 inputs
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# 7 columns we do not use
DROP_COLUMNS = [
    "CVD Risk Score",
    "Blood Pressure (mmHg)",
    "Height (m)",
    "BMI",
    "Waist-to-Height Ratio",
    "Blood Pressure Category",
    "Estimated LDL (mg/dL)",
]


def load_data(path=DATA_PATH):
    """Read the CSV and return X (14 inputs) and y (risk level)."""
    df = pd.read_csv(path)
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def get_preprocessor():
    """
    Build the cleaning steps (not fitted yet).

    Numbers: fill empty values with the median, then scale.
    Text:    fill empty values with the most common value, then
             change to 0/1 columns (one-hot encoding).
    """
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    text_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", text_steps, CATEGORICAL_FEATURES),
    ])


def get_split(test_size=0.2, random_state=42):
    """80% training and 20% testing, same split for everyone."""
    X, y = load_data()
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
