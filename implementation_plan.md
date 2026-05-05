# Customer Churn Predictor: Implementation Plan & Guidelines

This document provides a comprehensive, phased implementation plan and detailed guidelines based on the Project Requirements Document (PRD) for the Customer Churn Predictor: End-to-End MLOps Pipeline. Based on recent feedback, Dockerization and Cloud Deployment have been scoped out for now to focus on a robust ML pipeline and API backend.

## Goal Description
Build and package a production-ready Machine Learning pipeline to predict customer churn. The project transitions from static Jupyter Notebooks to a robust, scalable REST API serving real-time predictions. The end goal is a high-performance local API returning prediction probabilities with a latency of < 200ms and gracefully handling malformed requests, built using software engineering best practices.

## User Review Required

> [!IMPORTANT]
> - **Dataset Instructions:** We will use the standard **Telco Customer Churn** dataset. Because Kaggle requires a personal account for downloads, please do the following before we begin Phase 1:
>   1. Go to [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
>   2. Download the `WA_Fn-UseC_-Telco-Customer-Churn.csv` file.
>   3. I will create a `data/raw/` directory for you; please place the downloaded CSV inside that folder once it's created.

## Proposed Implementation Plan

The project is structured into two primary phases, focusing on the core ML pipeline and API development.

---

### Pre-requisites & Setup (Day 1)
- **Version Control:** Initialize a fresh local Git repository.
- **Dependency Management:** Use **Poetry**. Poetry is the industry standard for Python projects, handling both dependency resolution and virtual environments elegantly.
- **Scaffolding:** Create the modular directory structure outlined in the guidelines below.

---

### Phase 1: ML Pipeline (Days 1-3)
**Objective:** Develop a robust, modular ML training pipeline with SMOTE handling and MLflow tracking.

#### Task 1: Environment Setup & EDA
- Initialize Poetry environment and install core ML dependencies (`scikit-learn`, `xgboost`, `imbalanced-learn`, `pandas`, `jupyter`).
- You (the user) will place the Telco Churn CSV in the `data/raw/` directory.
- Create an EDA notebook to understand feature distributions and define the preprocessing steps required.

#### Task 2: Data Preprocessing & Engineering
- Implement data ingestion logic in `src/data/make_dataset.py`.
- Implement modular feature engineering (handling missing values, One-Hot/Label Encoding, scaling) in `src/features/build_features.py`.
- Implement SMOTE to handle the minority churn class. **Note:** Ensure SMOTE is applied *only* to the training set to prevent data leakage.

#### Task 3: Model Training & Tracking
- Implement training logic in `src/models/train_model.py`.
- Integrate `MLflow` for experiment tracking.
- Train a baseline model (Random Forest) and an optimized model (XGBoost).
- Log hyperparameters and evaluate using Precision, Recall, and F1-Score (Target: > 0.75 on churn class).
- Serialize the best performing model (e.g., `model.xgb` or `model.pkl`) to the `models/` directory.

---

### Phase 2: API Development (Days 4-5)
**Objective:** Expose the trained model via a high-performance FastAPI REST API.

#### Task 1: Data Validation & Schema
- Add `fastapi`, `uvicorn`, and `pydantic` to Poetry dependencies.
- Create `src/api/schemas.py`.
- Define a Pydantic model representing the expected JSON payload for prediction based on the Telco dataset features. Enforce strict type checking.

#### Task 2: FastAPI Application
- Create `src/api/main.py`.
- Implement a `lifespan` context manager to load the XGBoost model into memory *once* at application startup.
- Implement `GET /health` endpoint for readiness/liveness probes.
- Implement `POST /predict` endpoint to accept the payload, run inference using functions from `src/models/predict_model.py`, and return the prediction and probability.

#### Task 3: Error Handling & Local Testing
- Ensure `422 Unprocessable Entity` is returned for invalid payloads (handled natively by Pydantic).
- Test locally using Swagger UI (`http://localhost:8000/docs`).
- Write unit tests for API endpoints using `pytest` and `fastapi.testclient.TestClient`.

## Detailed Guidelines

> [!TIP]
> To ensure high modularity and separation of concerns, we will use a structure inspired by the "Cookiecutter Data Science" template, adapted for an API-first approach.

1.  **Project Structure:**
    ```text
    ├── data/
    │   ├── raw/            # The original, immutable data dump (put Kaggle CSV here).
    │   └── processed/      # The final, canonical data sets for modeling.
    ├── notebooks/          # Jupyter notebooks for EDA and experimentation.
    ├── src/                # Core source code of the project.
    │   ├── __init__.py
    │   ├── data/           # Scripts to load and process raw data.
    │   │   └── make_dataset.py
    │   ├── features/       # Scripts to turn raw data into features for modeling.
    │   │   └── build_features.py
    │   ├── models/         # Scripts to train models and use trained models for prediction.
    │   │   ├── train_model.py
    │   │   └── predict_model.py
    │   ├── api/            # FastAPI application code.
    │   │   ├── main.py
    │   │   └── schemas.py
    │   └── utils/          # Shared utility functions (logging, config parsing).
    ├── models/             # Serialized model artifacts (e.g., model.xgb).
    ├── tests/              # Unit tests for data, features, models, and api.
    ├── .gitignore          # Git ignore file (excluding data/ and models/ and environments).
    └── pyproject.toml      # Poetry dependency and project configuration.
    ```
2.  **Model Loading Strategy:** Never load the model inside the `/predict` route handler. It must be loaded in the FastAPI `lifespan` event to ensure the < 200ms latency requirement.
3.  **Data Leakage Prevention:** Always apply `SMOTE` *after* splitting the data into training and validation sets. Applying it before the split will artificially inflate validation metrics.
4.  **Imbalanced Metrics:** Focus strictly on the F1-Score for the minority class (Churn = 1), as Accuracy is a misleading metric for imbalanced datasets.

## Verification Plan

### Automated Tests
- Run `pytest tests/` to verify data preprocessing logic and API endpoint responses (200 OK, 422 Validation Error).
- API load testing script to verify latency is `< 200ms` under light local load.

### Manual Verification
- Review MLflow dashboard locally to confirm training runs are logged and F1-score > 0.75 is achieved.
- Spin up the FastAPI application (`uvicorn src.api.main:app`) and manually test the `/health` and `/predict` endpoints using curl or Swagger UI.
