from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import logging
from pathlib import Path
import sys

# Add root project path so src imports work when running from different dirs
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.api.schemas import CustomerData, PredictionResponse
from src.features.build_features import preprocess_input_data

logger = logging.getLogger(__name__)

# Global variables to hold models
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading ML models...")
    model_dir = Path(__file__).parent.parent.parent / "models"
    
    try:
        ml_models["preprocessor"] = joblib.load(model_dir / "preprocessor.joblib")
        ml_models["model"] = joblib.load(model_dir / "model.joblib")
        logger.info("Models loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise
        
    yield
    # Shutdown
    ml_models.clear()

app = FastAPI(
    title="Customer Churn Predictor API",
    description="API for predicting customer churn using a stacked ensemble model.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", tags=["Health"])
async def health_check():
    """Returns 200 if the API is up and models are loaded."""
    if "model" in ml_models and "preprocessor" in ml_models:
        return {"status": "ok", "message": "API and ML models are ready."}
    else:
        raise HTTPException(status_code=503, detail="Models not loaded properly.")

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_churn(customer: CustomerData):
    """Predicts churn for a given customer."""
    try:
        # Convert incoming JSON payload to DataFrame
        df = pd.DataFrame([customer.model_dump()])
        
        # 1. Custom Preprocessing (Engineering features)
        df_clean = preprocess_input_data(df)
        
        # 2. Sklearn Preprocessing (Imputing, Scaling, Encoding)
        X_transformed = ml_models["preprocessor"].transform(df_clean)
        
        # 3. Inference
        model = ml_models["model"]
        y_proba = model.predict_proba(X_transformed)[:, 1]
        
        # 4. Use optimized threshold if available
        threshold = getattr(model, "optimal_threshold_", 0.5)
        y_pred = int(y_proba[0] >= threshold)
        
        return PredictionResponse(
            churn_prediction=y_pred,
            churn_probability=float(y_proba[0])
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
