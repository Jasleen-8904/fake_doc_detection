import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Fake Document Detection System")

st.title("Fake Document Detection System")
st.subheader("Upload document details to check if it is Genuine or Fake")

# -----------------------------
# Sample Training Dataset
# -----------------------------

data = pd.DataFrame({
    "missing_fields": [0, 1, 2, 0, 3, 1, 0, 2],
    "format_error": [0, 1, 1, 0, 1, 0, 0, 1],
    "duplicate_id": [0, 1, 0, 0, 1, 1, 0, 1],
    "text_confidence": [95, 60, 70, 98, 40, 75, 92, 55],
    "document_status": [1, 0, 0, 1, 0, 0, 1, 0]
})

X = data.drop("document_status", axis=1)
y = data["document_status"]

model = RandomForestClassifier()
model.fit(X, y)

# -----------------------------
# User Input
# -----------------------------

st.header("Enter Document Details")

missing_fields = st.number_input(
    "Number of Missing Fields",
    min_value=0,
    max_value=10,
    value=0
)

format_error = st.selectbox(
    "Format Error Present?",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

duplicate_id = st.selectbox(
    "Duplicate ID Found?",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

text_confidence = st.slider(
    "OCR Text Confidence (%)",
    min_value=0,
    max_value=100,
    value=90
)

# -----------------------------
# Prediction
# -----------------------------

if st.button("Check Document"):

    input_data = pd.DataFrame({
        "missing_fields": [missing_fields],
        "format_error": [format_error],
        "duplicate_id": [duplicate_id],
        "text_confidence": [text_confidence]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Document Status: Genuine")
        st.write(f"Confidence Score: {round(max(probability)*100, 2)}%")
        st.write("Recommendation: Safe for Verification")
    else:
        st.error("Document Status: Fake")
        st.write(f"Confidence Score: {round(max(probability)*100, 2)}%")
        st.write("Recommendation: Manual Review Required")


