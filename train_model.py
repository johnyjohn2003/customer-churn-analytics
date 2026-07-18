import pandas as pd
import numpy as np
import os
import json
import math

csv_path = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\data\customer_churn_data.csv"
model_dir = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\models"

if not os.path.exists(csv_path):
    print("Error: Dataset file not found! Run generate_data.py first.")
    exit(1)

print("Loading customer churn dataset...")
df = pd.read_csv(csv_path)

# Drop CustomerID
df_clean = df.drop(columns=["CustomerID"])

# Factorize categorical columns manually in python
gender_map = {"Male": 0, "Female": 1}
df_clean["Gender"] = df_clean["Gender"].map(gender_map)

payment_map = {"Credit Card": 0, "Bank Transfer": 1, "Electronic Check": 2}
df_clean["PaymentMethod"] = df_clean["PaymentMethod"].map(payment_map)

# Split into Churn (1) and No Churn (0)
df_churn = df_clean[df_clean["Churn"] == 1]
df_no_churn = df_clean[df_clean["Churn"] == 0]

total_count = len(df_clean)
prior_churn = len(df_churn) / total_count
prior_no_churn = len(df_no_churn) / total_count

# Calculate Mean and Variance for numerical columns per class
features = ["Age", "Gender", "Tenure", "UsageFrequency", "SupportCalls", "MonthlyBill", "PaymentMethod"]
model_params = {
    "priors": {
        "churn": prior_churn,
        "no_churn": prior_no_churn
    },
    "stats": {}
}

for col in features:
    model_params["stats"][col] = {
        "churn": {
            "mean": float(df_churn[col].mean()),
            "var": float(df_churn[col].var() + 1e-9) # add epsilon to prevent division by zero
        },
        "no_churn": {
            "mean": float(df_no_churn[col].mean()),
            "var": float(df_no_churn[col].var() + 1e-9)
        }
    }

# Save model parameters as JSON
os.makedirs(model_dir, exist_ok=True)
json_path = os.path.join(model_dir, "churn_model.json")
with open(json_path, "w") as f:
    json.dump(model_params, f, indent=4)

print(f"Pure Python Gaussian Naive Bayes model saved successfully at: {json_path}")

# Quick testing accuracy locally
def calculate_likelihood(val, mean, var):
    exponent = math.exp(-((val - mean) ** 2) / (2 * var))
    return (1 / math.sqrt(2 * math.pi * var)) * exponent

def predict_single(row):
    # Calculate churn score
    post_churn = math.log(prior_churn)
    post_no_churn = math.log(prior_no_churn)
    
    for col in features:
        val = row[col]
        
        # Churn probability contribution
        l_churn = calculate_likelihood(val, model_params["stats"][col]["churn"]["mean"], model_params["stats"][col]["churn"]["var"])
        post_churn += math.log(max(l_churn, 1e-9))
        
        # No churn probability contribution
        l_no_churn = calculate_likelihood(val, model_params["stats"][col]["no_churn"]["mean"], model_params["stats"][col]["no_churn"]["var"])
        post_no_churn += math.log(max(l_no_churn, 1e-9))
        
    return 1 if post_churn > post_no_churn else 0

predictions = df_clean.apply(predict_single, axis=1)
accuracy = (predictions == df_clean["Churn"]).mean()
print(f"Model validation accuracy: {accuracy * 100:.2f}%")
