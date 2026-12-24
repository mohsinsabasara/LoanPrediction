
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="centered"
)

# Load trained model
model = joblib.load("loan_default_model.pkl")

# Application title
st.title("🏦 Loan Default Prediction")
st.write("Random Forest Machine Learning Model")

st.divider()

# Customer input fields
st.subheader("Enter Customer Details")

age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=100,
    value=35
)

income = st.number_input(
    "Annual Income (₹)",
    min_value=0,
    max_value=10000000,
    value=800000,
    step=10000
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=780
)

loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    max_value=10000000,
    value=200000,
    step=10000
)

# Prediction button
if st.button("Predict Loan Default", type="primary"):

    # Create input dataframe
    new_customer = pd.DataFrame({
        "Age": [age],
        "Income": [income],
        "Credit_Score": [credit_score],
        "Loan_Amount": [loan_amount]
    })

    # Prediction
    prediction = model.predict(new_customer)

    # Probability
    probability = model.predict_proba(new_customer)

    default_probability = probability[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Customer is predicted to Default")
    else:
        st.success("✅ Customer is predicted NOT to Default")

    st.metric(
        "Estimated Default Probability",
        f"{default_probability * 100:.2f}%"
    )

    st.progress(float(default_probability))

    st.caption(
        "This is an educational prediction, "
        "not an actual loan approval decision."
    )
