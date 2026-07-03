import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# -----------------------------------
# Load Dataset
# -----------------------------------
df = pd.read_excel("Banking_Lasso_Regression_Dataset.xlsx")

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# -----------------------------------
# Prepare Features
# -----------------------------------
X = df.drop("Monthly_Banking_Cost", axis=1)

# Train Scaler
scaler = StandardScaler()
scaler.fit(X)

# -----------------------------------
# Load Saved Model
# -----------------------------------
with open("model_pickle", "rb") as f:
    model = pickle.load(f)

# -----------------------------------
# Streamlit Page
# -----------------------------------
st.set_page_config(
    page_title="Banking Cost Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Banking Monthly Cost Prediction")
st.write("Predict the Monthly Banking Cost using Lasso Regression.")

st.divider()

# -----------------------------------
# User Inputs
# -----------------------------------

age = st.number_input(
    "Age",
    min_value=18,
    max_value=80,
    value=30
)

income = st.number_input(
    "Annual Income (₹)",
    min_value=100000,
    max_value=5000000,
    value=500000
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=700
)

account_balance = st.number_input(
    "Account Balance (₹)",
    min_value=0,
    max_value=5000000,
    value=100000
)

loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    max_value=5000000,
    value=300000
)

loan_term = st.number_input(
    "Loan Term (Years)",
    min_value=1,
    max_value=30,
    value=10
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0,
    max_value=40,
    value=5
)

transactions = st.number_input(
    "Transactions Per Month",
    min_value=0,
    max_value=200,
    value=40
)

existing_loans = st.number_input(
    "Existing Loans",
    min_value=0,
    max_value=10,
    value=1
)

digital_usage = st.slider(
    "Digital Banking Usage",
    0,
    100,
    60
)

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("Predict Monthly Cost"):

    input_df = pd.DataFrame({
        "Age":[age],
        "Annual_Income":[income],
        "Credit_Score":[credit_score],
        "Account_Balance":[account_balance],
        "Loan_Amount":[loan_amount],
        "Loan_Term_Years":[loan_term],
        "Employment_Years":[employment_years],
        "Transactions_Per_Month":[transactions],
        "Existing_Loans":[existing_loans],
        "Digital_Banking_Usage":[digital_usage]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.success(
        f"💰 Predicted Monthly Banking Cost : ₹ {prediction[0]:,.2f}"
    )

    st.subheader("Customer Details")
    st.dataframe(input_df)