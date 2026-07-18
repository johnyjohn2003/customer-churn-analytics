import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

num_customers = 1000

print("Generating synthetic customer churn dataset...")

data = {
    "CustomerID": [f"CUST-{1000 + i}" for i in range(num_customers)],
    "Age": np.random.randint(18, 70, size=num_customers),
    "Gender": np.random.choice(["Male", "Female"], size=num_customers),
    "Tenure": np.random.randint(1, 72, size=num_customers), # Months
    "UsageFrequency": np.random.randint(1, 30, size=num_customers), # Times per month
    "SupportCalls": np.random.randint(0, 10, size=num_customers),
    "MonthlyBill": np.round(np.random.uniform(20.0, 150.0, size=num_customers), 2),
    "PaymentMethod": np.random.choice(["Credit Card", "Bank Transfer", "Electronic Check"], size=num_customers)
}

df = pd.DataFrame(data)

# Churn logic: Higher support calls, higher bills, lower tenure, lower usage increases probability of churn
churn_prob = (
    df["SupportCalls"] * 0.15 +
    (df["MonthlyBill"] / 150.0) * 0.25 -
    (df["Tenure"] / 72.0) * 0.3 -
    (df["UsageFrequency"] / 30.0) * 0.2 +
    np.random.normal(0, 0.1, size=num_customers)
)

df["Churn"] = (churn_prob > 0.1).astype(int)

# Ensure output path exists
os.makedirs(r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\data", exist_ok=True)
csv_path = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\data\customer_churn_data.csv"
df.to_csv(csv_path, index=False)

print(f"Dataset saved successfully at: {csv_path}")
print(df.head())
print("\nChurn Distribution:")
print(df["Churn"].value_counts(normalize=True))
