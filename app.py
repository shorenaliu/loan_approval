import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Scoring Dashboard",
    layout="wide"
)

st.title("Loan Approval Scoring Dashboard")
st.write("BUS 458 Interactive Decision Tool")

st.divider()

st.header("Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

folder = Path(__file__).parent
with open("my_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
threshold = saved_data["threshold"]

with open(folder / "scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.title("Loan Approval Prediction")
st.caption("BUS 458 classroom demonstration. Use fictional data only; not for actual lending decisions.")

with st.form("loan"):
    amount = st.number_input("Requested loan amount ($)", min_value=0, value=10000)
    fico = st.number_input("FICO score", min_value=300, max_value=850, value=700)
    income = st.number_input("Monthly gross income ($)", min_value=0, value=5000)
    housing = st.number_input("Monthly housing payment ($)", min_value=0, value=1200)
    bankrupt = st.checkbox("Ever bankrupt or foreclosed")
    reason = st.selectbox("Loan reason", ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation", "home_improvement", "major_purchase", "other"], format_func=lambda x: x.replace("conslidation", "consolidation").replace("_", " ").title())
    status = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"], format_func=lambda x: x.replace("_", " ").title())
    sector = st.selectbox("Employment sector", ["Unknown", "communication_services", "consumer_discretionary", "consumer_staples", "energy", "financials", "health_care", "industrials", "information_technology", "materials", "real_estate", "utilities"], format_func=lambda x: x.replace("_", " ").title())
    lender = st.selectbox("Lender", ["A", "B", "C"])
    submitted = st.form_submit_button("Predict")

if submitted:
    data = pd.DataFrame([{
        "Requested_Loan_Amount": amount,
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": int(bankrupt),
        "Reason": reason,
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Lender": lender,
    }])
    data = pd.get_dummies(data).reindex(columns=model.feature_names_in_, fill_value=0).astype(float)
    numerical_cols = list(scaler.feature_names_in_)
    data[numerical_cols] = scaler.transform(data[numerical_cols])
    probability = model.predict_proba(data)[0, 1]
    prediction = int(probability >= threshold)

    st.metric("Predicted approval probability", f"{probability:.2%}")

    if prediction == 1:
        st.info("Model classification: Above approval threshold")
    else:
        st.warning("Model classification: Below approval threshold")

    st.caption("Classification threshold: 15%")
    st.caption("Actual loan approval is not guaranteed.")
