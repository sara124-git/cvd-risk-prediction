"""
Cardiovascular Disease Risk Prediction - web page (Streamlit).

Run from the main project folder:
    streamlit run app/app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "pipeline.pkl"

st.set_page_config(page_title="CVD Risk Prediction", page_icon="❤️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# (label, minimum, maximum, default, step) for the 9 number inputs.
# The last two numbers in each help text are the range seen in the training data.
NUMBERS = {
    "Age": ("Age (years)", 18, 100, 46, 1, "25 to 79"),
    "Weight (kg)": ("Weight (kg)", 40.0, 200.0, 87.0, 0.5, "50 to 120"),
    "Height (cm)": ("Height (cm)", 130.0, 220.0, 176.0, 0.5, "150 to 200"),
    "Abdominal Circumference (cm)": ("Abdominal circumference (cm)", 50.0, 160.0, 92.0, 0.5, "70 to 120"),
    "Systolic BP": ("Systolic BP (mmHg)", 80, 220, 125, 1, "90 to 179"),
    "Diastolic BP": ("Diastolic BP (mmHg)", 40, 140, 82, 1, "60 to 119"),
    "Total Cholesterol (mg/dL)": ("Total cholesterol (mg/dL)", 80, 400, 197, 1, "100 to 300"),
    "HDL (mg/dL)": ("HDL cholesterol (mg/dL)", 20, 120, 56, 1, "30 to 89"),
    "Fasting Blood Sugar (mg/dL)": ("Fasting blood sugar (mg/dL)", 50, 400, 115, 1, "70 to 198"),
}
TRAIN_RANGE = {
    "Age": (25, 79), "Weight (kg)": (50, 120), "Height (cm)": (150, 200),
    "Abdominal Circumference (cm)": (70, 120), "Systolic BP": (90, 179),
    "Diastolic BP": (60, 119), "Total Cholesterol (mg/dL)": (100, 300),
    "HDL (mg/dL)": (30, 89), "Fasting Blood Sugar (mg/dL)": (70, 198),
}
YES_NO = {"N": "No", "Y": "Yes"}

RESULT_TEXT = {
    "LOW": ("Low risk", st.success),
    "INTERMEDIARY": ("Intermediate risk", st.warning),
    "HIGH": ("High risk", st.error),
}

# ---------------------------------------------------------------- page
st.title("Cardiovascular Disease Risk Prediction")
st.write("Enter the patient details and click **Predict** to see the risk level (Low, Intermediate or High).")

if not MODEL_PATH.exists():
    st.error("Model file not found: model/pipeline.pkl. Pull the latest main branch and try again.")
    st.stop()

model = load_model()

with st.form("patient_form"):
    st.subheader("Patient details")
    left, right = st.columns(2)

    values = {}
    keys = list(NUMBERS)
    for i, key in enumerate(keys):
        label, lo, hi, default, step, _ = NUMBERS[key]
        column = left if i % 2 == 0 else right
        with column:
            values[key] = st.number_input(
                label, min_value=lo, max_value=hi, value=default, step=step,
                help="Range in the training data: " + NUMBERS[key][5],
            )

    st.subheader("Lifestyle and history")
    c1, c2, c3 = st.columns(3)
    with c1:
        values["Sex"] = st.selectbox("Sex", ["F", "M"], format_func=lambda x: {"F": "Female", "M": "Male"}[x])
        values["Smoking Status"] = st.selectbox("Smoker", ["N", "Y"], format_func=YES_NO.get)
    with c2:
        values["Diabetes Status"] = st.selectbox("Diabetes", ["N", "Y"], format_func=YES_NO.get)
        values["Family History of CVD"] = st.selectbox("Family history of heart disease", ["N", "Y"], format_func=YES_NO.get)
    with c3:
        values["Physical Activity Level"] = st.selectbox("Physical activity", ["Low", "Moderate", "High"])

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    patient = pd.DataFrame([values])[list(model.feature_names_in_)]

    outside = [NUMBERS[k][0] for k, (lo, hi) in TRAIN_RANGE.items() if not lo <= values[k] <= hi]
    if outside:
        st.info("These values are outside the range of our training data, so the result may be less reliable: "
                + ", ".join(outside) + ".")

    prediction = model.predict(patient)[0]
    probabilities = dict(zip(model.classes_, model.predict_proba(patient)[0]))

    text, show = RESULT_TEXT[prediction]
    show("Predicted risk level: **" + text + "**")

    st.write("Probability of each level:")
    for level in ["LOW", "INTERMEDIARY", "HIGH"]:
        p = float(probabilities[level])
        st.progress(p, text=f"{RESULT_TEXT[level][0]}: {p * 100:.0f}%")

st.divider()
st.caption(
    "Model: Gradient Boosting, trained on 1,529 patients (Jamalpur Medical College Hospital, Bangladesh). "
    "Accuracy is about 66% on test data, so the result can be wrong. "
    "This page is for study only and is not medical advice."
)