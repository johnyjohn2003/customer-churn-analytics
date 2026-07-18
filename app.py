from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
import math
import os

app = FastAPI(
    title="Customer Churn Analytics & Prediction API",
    description="REST API using a pure Python Gaussian Naive Bayes model to predict customer churn probability.",
    version="1.0.0"
)

model_path = r"C:\Users\ACER\.gemini\antigravity-ide\scratch\customer_churn_analytics\models\churn_model.json"
model_params = None

if os.path.exists(model_path):
    with open(model_path, "r") as f:
        model_params = json.load(f)
else:
    print("Warning: model parameters not found. Run train_model.py first.")

class CustomerData(BaseModel):
    Age: int = Field(..., ge=18, le=100, example=35)
    Gender: str = Field(..., regex="^(Male|Female)$", example="Female")
    Tenure: int = Field(..., ge=1, le=120, example=12)
    UsageFrequency: int = Field(..., ge=1, le=30, example=15)
    SupportCalls: int = Field(..., ge=0, le=20, example=2)
    MonthlyBill: float = Field(..., ge=10.0, le=300.0, example=85.50)
    PaymentMethod: str = Field(..., regex="^(Credit Card|Bank Transfer|Electronic Check)$", example="Credit Card")

def calculate_likelihood(val, mean, var):
    exponent = math.exp(-((val - mean) ** 2) / (2 * var))
    return (1 / math.sqrt(2 * math.pi * var)) * exponent

@app.get("/")
def home():
    return {
        "status": "online",
        "model_loaded": model_params is not None,
        "message": "Welcome to the Customer Churn Prediction API"
    }

@app.post("/predict")
def predict_churn(customer: CustomerData):
    if model_params is None:
        raise HTTPException(status_code=503, detail="Machine Learning model parameters not loaded.")
        
    try:
        # Preprocess features manually
        gender_val = 0 if customer.Gender == "Male" else 1
        
        payment_map = {"Credit Card": 0, "Bank Transfer": 1, "Electronic Check": 2}
        payment_val = payment_map[customer.PaymentMethod]
        
        features_dict = {
            "Age": customer.Age,
            "Gender": gender_val,
            "Tenure": customer.Tenure,
            "UsageFrequency": customer.UsageFrequency,
            "SupportCalls": customer.SupportCalls,
            "MonthlyBill": customer.MonthlyBill,
            "PaymentMethod": payment_val
        }
        
        priors = model_params["priors"]
        stats = model_params["stats"]
        
        # Calculate scores
        post_churn = math.log(priors["churn"])
        post_no_churn = math.log(priors["no_churn"])
        
        for col, val in features_dict.items():
            # Churn likelihood
            l_churn = calculate_likelihood(val, stats[col]["churn"]["mean"], stats[col]["churn"]["var"])
            post_churn += math.log(max(l_churn, 1e-9))
            
            # No churn likelihood
            l_no_churn = calculate_likelihood(val, stats[col]["no_churn"]["mean"], stats[col]["no_churn"]["var"])
            post_no_churn += math.log(max(l_no_churn, 1e-9))
            
        # Standardize logs to probabilities
        # prob = exp(post_churn) / (exp(post_churn) + exp(post_no_churn))
        # To avoid overflow underflow, we shift log values
        max_log = max(post_churn, post_no_churn)
        val_churn = math.exp(post_churn - max_log)
        val_no_churn = math.exp(post_no_churn - max_log)
        prob = val_churn / (val_churn + val_no_churn)
        
        prediction = 1 if prob >= 0.5 else 0
        
        return {
            "churn_prediction": prediction,
            "churn_probability": round(prob, 4),
            "risk_status": "High Risk" if prediction == 1 else "Low Risk"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
