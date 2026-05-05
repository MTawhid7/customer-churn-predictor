# Project Requirements Document (PRD)

**Project Name:** Customer Churn Predictor: End-to-End MLOps Pipeline
**Document Version:** 1.0
**Status:** Draft / Active

---

## 1. Executive Summary
The objective of this project is to build, package, and deploy a production-ready Machine Learning pipeline that predicts customer churn (subscription cancellation). Moving beyond static exploratory data analysis in Jupyter Notebooks, this project emphasizes software engineering best practices, model lifecycle management, and scalable deployment. The final deliverable is a containerized, live REST API capable of serving real-time predictions securely and efficiently.

## 2. Goals & Success Metrics
*   **Business Goal:** Accurately identify customers at high risk of canceling their subscriptions so retention strategies can be proactively deployed.
*   **Engineering Goal:** Create an automated, reproducible, and fully containerized machine learning pipeline.
*   **Success Metrics:**
    *   **Model Performance:** Achieve a minimum F1-Score of 0.75 on the minority (churn) class.
    *   **API Latency:** Maintain an average response time of `< 200ms` for a single prediction request.
    *   **Uptime/Reliability:** Graceful error handling for 100% of malformed requests (no server crashes due to bad data).
    *   **Portability:** The application must run via a single `docker run` command on any host machine.

## 3. Scope
### 3.1. In-Scope
*   Data preprocessing, feature engineering, and handling of class imbalance (using SMOTE).
*   Training and evaluating baseline models (Random Forest) and an optimized model (XGBoost).
*   Experiment tracking and model serialization.
*   Development of a REST API to serve predictions.
*   Strict data validation using a predefined schema.
*   Dockerization of the application.
*   Cloud deployment to a serverless container platform.

### 3.2. Out-of-Scope
*   Real-time data streaming or continuous training (CI/CD pipeline for model retraining).
*   Front-end web application or dashboard interface.
*   User authentication or API key management (API will be public for portfolio demonstration).
*   Integration with a live database (model will be trained on a static, exported CSV).

## 4. System Architecture & Tech Stack
| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Industry standard for ML and backend scripting. |
| **Core ML** | `scikit-learn`, `xgboost`, `imbalanced-learn` | Robust implementation of trees and SMOTE. |
| **Model Tracking** | `MLflow` | Standardized tracking of hyperparameters and metrics. |
| **API Framework** | FastAPI, `uvicorn` | High performance, async-capable, native data validation. |
| **Data Validation** | Pydantic | Enforces strict type checking before model inference. |
| **Containerization** | Docker | Ensures environment parity between local and cloud. |
| **Cloud Hosting** | Google Cloud Run / AWS App Runner / Render | Serverless execution, scales to zero, easy to expose. |

## 5. Functional Requirements
**FR-1: Data Processing & Training Pipeline**
*   The system must include modular Python scripts to clean data, encode categorical variables, and apply SMOTE to the training set only.
*   The system must track all training runs, logging parameters (e.g., max_depth, learning_rate) and metrics (Precision, Recall, F1-Score).
*   The pipeline must output a serialized model artifact (e.g., `model.json` or `model.pkl`).

**FR-2: API Endpoints**
*   **`GET /health`**: Returns a `200 OK` status to verify the API is live and the model is loaded in memory.
*   **`POST /predict`**: Accepts a JSON payload containing customer features.
    *   *Behavior:* Passes data to the loaded XGBoost model.
    *   *Response:* Returns a JSON object containing the binary prediction (`0` or `1`) and the probability score (e.g., `0.87`).

## 6. Non-Functional Requirements
*   **Performance:** The model must be loaded into memory only once during the application startup event (`lifespan` context manager in FastAPI), never during individual request calls.
*   **Error Handling:** If a client submits data with missing required fields or incorrect data types, the API must return a `422 Unprocessable Entity` error with an exact description of what went wrong.
*   **Container Optimization:** The final Docker image must utilize a slim base image (e.g., `python:3.10-slim`) to minimize deployment time and cost.

## 7. Milestones & Implementation Phases
1.  **Phase 1: ML Pipeline (Days 1-3)**
    *   Dataset selection and exploratory analysis.
    *   Scripting the cleaning, SMOTE application, and model training.
    *   Integrating MLflow for tracking.
2.  **Phase 2: API Development (Days 4-5)**
    *   Defining the Pydantic schema based on the dataset features.
    *   Building the FastAPI application and the `/predict` endpoint.
    *   Local testing via Swagger UI (`http://localhost:8000/docs`).
3.  **Phase 3: Containerization & Deployment (Days 6-7)**
    *   Writing the `.dockerignore` and `Dockerfile`.
    *   Building and testing the image locally.
    *   Pushing to a container registry and deploying to the cloud provider.
