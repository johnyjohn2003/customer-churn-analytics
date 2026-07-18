# 📊 Customer Churn Analytics Platform

A complete production-ready Data Analytics and Machine Learning pipeline that generates synthetic customer profiles, processes data, trains a Random Forest Classifier to predict retention risk, and deploys both a **FastAPI REST API** and an interactive **Streamlit Dashboard** for visualization.

---

## 🚀 Key Features

* **Synthetic Data Generation**: Creates customer profiles tracking Age, Tenure, usage metrics, support calls, billing information, and churn status.
* **Exploratory Data Analysis (EDA)**: Interactive data visualizations showing correlation heatmaps, tenure histograms, and support call statistics.
* **Machine Learning Pipeline**: Data pre-processing (StandardScaler, LabelEncoder), random forest classification training, feature importance scoring, and model serialization (`joblib`).
* **Inference REST API**: FastAPI backend endpoint exposing real-time prediction capabilities.
* **Interactive Dashboard**: Streamlit interface displaying telemetry stats, tables, graphs, and a dynamic sidebar predictor form.

---

## 🛠️ Tech Stack

* **Data Engineering & ML**: Python, Pandas, NumPy, Scikit-Learn
* **Inference API**: FastAPI, Uvicorn, Pydantic
* **Frontend Analytics**: Streamlit, Matplotlib, Seaborn
* **Serialization**: Joblib

---

## 📂 Project Structure

```
customer_churn_analytics/
├── data/
│   └── customer_churn_data.csv   # Synthesized customer database
├── models/
│   ├── churn_model.pkl           # Serialized Random Forest model
│   ├── scaler.pkl                # Pre-processing scaler
│   └── le_*.pkl                  # Label encoders
├── generate_data.py              # Script to build data CSV
├── train_model.py                # Script to fit model & output metrics
├── app.py                        # FastAPI REST API script
├── dashboard.py                  # Streamlit dashboard script
├── requirements.txt              # Project packages
└── README.md                     # Documentation
```

---

## ⚙️ Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
```bash
python generate_data.py
```

### 3. Train Model
```bash
python train_model.py
```

### 4. Run API Server (FastAPI)
```bash
uvicorn app:app --reload --port 8000
```
Visit API Documentation at `http://127.0.0.1:8000/docs`.

### 5. Launch Streamlit Analytics Dashboard
```bash
streamlit run dashboard.py
```

---

## 📊 API Documentation

### POST `/predict`
Exposes the model to predict the risk status of a specific customer.

* **Payload Request**:
```json
{
  "Age": 34,
  "Gender": "Male",
  "Tenure": 12,
  "UsageFrequency": 15,
  "SupportCalls": 3,
  "MonthlyBill": 75.0,
  "PaymentMethod": "Credit Card"
}
```

* **Response Output**:
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.654,
  "risk_status": "High Risk"
}
```

---

## 📝 Resume Impact Points
* *"Built a customer churn analytical pipeline using Python (Pandas/Scikit-Learn) to classify customer retention risks with a Random Forest model."*
* *"Deployed a dual-service interface consisting of a FastAPI REST endpoint for real-time model inference and an interactive Streamlit dashboard for telemetry visualization."*
