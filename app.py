import os
import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("final_credit_risk_model.pkl")

# Load ALL encoders
encoders = {col: joblib.load(f"{col}_encoder.pkl")
            for col in ["Sex", "Housing",
                        "Saving accounts",
                        "Checking account"]}

# Load target encoder
le_target = joblib.load("target_encoder.pkl")

# App title
st.title("Credit Risk Prediction App ")
st.write("Enter applicant information to predict if the credit risk is good or bad")

# Input fields
age              = st.number_input("Age", min_value=18, max_value=100, value=30)
sex              = st.selectbox("Sex", ["male", "female"])
job              = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)
housing          = st.selectbox("Housing", ["own", "rent", "free"])
saving_accounts  = st.selectbox("Saving Accounts", ["little", "moderate", "rich", "quite rich"])
checking_account = st.selectbox("Checking Account", ["little", "moderate", "rich"])
credit_amount    = st.number_input("Credit Amount", min_value=0, value=1000)
duration         = st.number_input("Duration (months)", min_value=1, value=12)

# Predict button
if st.button("Predict Credit Risk"):

    try:
        # Encode inputs in CORRECT ORDER 
        input_data = pd.DataFrame({
            "Age"              : [age],
            "Sex"              : [encoders["Sex"].transform([sex])[0]],
            "Job"              : [job],
            "Housing"          : [encoders["Housing"].transform([housing])[0]],
            "Saving accounts"  : [encoders["Saving accounts"].transform([saving_accounts])[0]],
            "Checking account" : [encoders["Checking account"].transform([checking_account])[0]],
            "Credit amount"    : [credit_amount],
            "Duration"         : [duration]
        })

        # Make prediction
        pred = model.predict(input_data)[0]

        # Show result
        if pred == 1:
            st.success(" Good Credit Risk — Loan can be Approved!")
        else:
            st.error(" Bad Credit Risk — Loan should be Rejected!")

        # Show input summary
        st.subheader(" Input Summary")
        st.dataframe(pd.DataFrame({
            "Feature" : ["Age", "Sex", "Job", "Housing",
                        "Saving Accounts", "Checking Account",
                        "Credit Amount", "Duration"],
            "Value"   : [age, sex, job, housing,
                        saving_accounts, checking_account,
                        credit_amount, duration]
        }))

    except Exception as e:
        st.error(f" Error: {e}")