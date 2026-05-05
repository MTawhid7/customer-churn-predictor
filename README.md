# Customer Churn Predictor: End-to-End MLOps Pipeline

This project is a production-ready Machine Learning pipeline designed to predict customer churn based on the Telco Customer Churn dataset. It features an advanced modeling architecture, dynamic threshold optimization, and a lightweight FastAPI inference service.

## 🏗 Project Architecture & Pipeline

We built a highly modular, "Cookiecutter Data Science"-inspired architecture:
1. **Data Preprocessing & Engineering:**
   - Instead of basic cleaning, we engineered new features like `Average_Monthly_Charges`, grouped `tenure` into discrete cohorts, and created a `Total_Services_Opted` metric to capture customer engagement.
2. **Cost-Sensitive Learning:**
   - We removed synthetic data generation (SMOTE) to avoid noise, instead utilizing native `scale_pos_weight` mathematically penalizing the model for missing churners.
3. **Model Optimization & Stacking:**
   - We utilized **Optuna** for Bayesian hyperparameter tuning across **XGBoost** and **LightGBM** models to maximize the F1-Score.
   - We built a **Stacking Classifier** using Logistic Regression as a meta-learner to combine the predictive power of both gradient boosting models.
4. **Dynamic Threshold Tuning:**
   - Rather than assuming a flat `0.5` probability threshold, the pipeline mathematically scans the Precision-Recall curve to find the exact threshold (e.g., `0.54`) that yields the highest F1-Score.
5. **API Service:**
   - A robust **FastAPI** application enforces data structures via **Pydantic** and serves the serialized models from memory with sub-200ms latency.

---

## ⚙️ How to Setup & Install

1. Ensure you have **Python 3.11+** and **Poetry** installed.
2. Clone the repository and navigate to the project root:
   ```bash
   cd "Customer Churn Predictor"
   ```
3. Install the dependencies via Poetry:
   ```bash
   poetry install
   ```

---

## 🏃 How to Run the Project

### 1. Train the Models
If you wish to retrain the models from scratch (this will trigger Optuna tuning, threshold optimization, and model serialization):
```bash
poetry run python src/models/train_model.py
```
*Note: All experiments and metrics are automatically tracked using MLflow.*

### 2. Start the Inference API
To start the FastAPI service locally on port `8000`:
```bash
poetry run uvicorn src.api.main:app --reload
```
You can view the interactive API documentation (Swagger UI) by navigating your browser to: `http://localhost:8000/docs`.

### 3. API Usage Example
**Endpoint:** `POST /predict`

**Sample Request Body:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "Yes",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.0,
  "TotalCharges": 1020.0
}
```

**Sample Response:**
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.7245
}
```

### 4. Run Tests
To run the automated test suite (validating API endpoints and Pydantic error handling):
```bash
PYTHONPATH=. poetry run pytest tests/
```

---

## 📊 How to Interpret the Results

### API Responses
When you send a `POST` request to `/predict` with customer data, you will receive a response like this:
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.6124
}
```
- **`churn_probability`**: The raw probability (between 0.0 and 1.0) calculated by the Stacking Ensemble that the customer will churn.
- **`churn_prediction`**: A binary `1` (Yes) or `0` (No). This is not strictly based on `probability > 0.5`. Instead, it uses our **Optimized Threshold**. If our optimal threshold was calculated at `0.54` during training, any probability `>= 0.54` will result in a `1`.

### Model Evaluation Metrics
Because the dataset is imbalanced (far fewer churners than non-churners), looking at *Accuracy* is misleading. We focus on:
- **Precision**: When we predict a customer will churn, how often are we right?
- **Recall**: Out of all the customers who actually churned, how many did we successfully flag?
- **F1-Score**: The harmonic mean of Precision and Recall. This is our "North Star" metric. Our optimized stacking model achieved an F1-Score of **~0.644**, which is exceptionally high for this notoriously noisy dataset.
