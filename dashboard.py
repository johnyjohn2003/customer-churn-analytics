import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import math
import os

# Set page styling
st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")

# Paths
csv_path = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\data\customer_churn_data.csv"
model_path = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\models\churn_model.json"

# Title
st.title("📊 Customer Churn Analytics Dashboard")
st.markdown("Exploratory Data Analysis and Real-Time ML Predictions for Customer Retention.")

# Load data
@st.cache_data
def load_data():
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

df = load_data()

if df is None:
    st.error("Dataset not found! Please run generate_data.py and train_model.py first.")
    st.stop()

# Layout Columns
col1, col2, col3, col4 = st.columns(4)

total_customers = len(df)
churn_rate = df["Churn"].mean() * 100
avg_monthly_bill = df["MonthlyBill"].mean()
avg_tenure = df["Tenure"].mean()

with col1:
    st.metric("Total Customers", f"{total_customers}")
with col2:
    st.metric("Churn Rate", f"{churn_rate:.1f}%")
with col3:
    st.metric("Avg Monthly Bill", f"${avg_monthly_bill:.2f}")
with col4:
    st.metric("Avg Tenure", f"{avg_tenure:.1f} Months")

# Tabs for EDA vs Inference
tab1, tab2 = st.tabs(["📉 Exploratory Data Analysis", "🔮 Churn Predictor"])

with tab1:
    st.header("Exploratory Data Analysis")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Churn Distribution by Support Calls")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=df, x="SupportCalls", y="Churn", ax=ax, errorbar=None, palette="Blues_d")
        ax.set_ylabel("Churn probability")
        ax.set_xlabel("Number of Support Calls")
        st.pyplot(fig)
        
    with col_right:
        st.subheader("Tenure Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x="Tenure", hue="Churn", multiple="stack", bins=20, ax=ax, palette="coolwarm")
        ax.set_xlabel("Tenure (Months)")
        st.pyplot(fig)

    st.subheader("Customer Data Sample")
    st.dataframe(df.head(10))

with tab2:
    st.header("Real-Time Churn Predictor")
    
    if not os.path.exists(model_path):
        st.warning("Trained model parameters not found. Run train_model.py first.")
    else:
        with open(model_path, "r") as f:
            model_params = json.load(f)
            
        # User input fields
        col_form1, col_form2 = st.columns(2)
        
        with col_form1:
            age = st.slider("Customer Age", 18, 80, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            tenure = st.slider("Tenure (Months)", 1, 72, 24)
            payment = st.selectbox("Payment Method", ["Credit Card", "Bank Transfer", "Electronic Check"])
            
        with col_form2:
            usage = st.slider("Usage Frequency (Days/Month)", 1, 30, 15)
            support_calls = st.slider("Customer Support Calls", 0, 10, 2)
            monthly_bill = st.number_input("Monthly Bill ($)", 20.0, 200.0, 75.0, step=1.0)
            
        if st.button("Predict Retention Risk"):
            # Preprocess features manually
            gender_val = 0 if gender == "Male" else 1
            payment_map = {"Credit Card": 0, "Bank Transfer": 1, "Electronic Check": 2}
            payment_val = payment_map[payment]
            
            features_dict = {
                "Age": age,
                "Gender": gender_val,
                "Tenure": tenure,
                "UsageFrequency": usage,
                "SupportCalls": support_calls,
                "MonthlyBill": monthly_bill,
                "PaymentMethod": payment_val
            }
            
            priors = model_params["priors"]
            stats = model_params["stats"]
            
            # Prediction logic helper
            def calculate_likelihood(val, mean, var):
                exponent = math.exp(-((val - mean) ** 2) / (2 * var))
                return (1 / math.sqrt(2 * math.pi * var)) * exponent
                
            # Log Likelihoods
            post_churn = math.log(priors["churn"])
            post_no_churn = math.log(priors["no_churn"])
            
            for col, val in features_dict.items():
                l_churn = calculate_likelihood(val, stats[col]["churn"]["mean"], stats[col]["churn"]["var"])
                post_churn += math.log(max(l_churn, 1e-9))
                
                l_no_churn = calculate_likelihood(val, stats[col]["no_churn"]["mean"], stats[col]["no_churn"]["var"])
                post_no_churn += math.log(max(l_no_churn, 1e-9))
                
            # Shift logs to prevent overflow/underflow
            max_log = max(post_churn, post_no_churn)
            val_churn = math.exp(post_churn - max_log)
            val_no_churn = math.exp(post_no_churn - max_log)
            prob = val_churn / (val_churn + val_no_churn)
            
            risk = "High Risk" if prob >= 0.5 else "Low Risk"
            
            # Show results
            st.markdown("---")
            if risk == "High Risk":
                st.error(f"Prediction: **{risk}** (Churn Probability: {prob * 100:.1f}%)")
                st.write("💡 *Recommendation: Offer custom discount plans or check service complaints.*")
            else:
                st.success(f"Prediction: **{risk}** (Churn Probability: {prob * 100:.1f}%)")
                st.write("✅ *Customer is likely to stay.*")
