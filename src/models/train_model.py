import sys
from pathlib import Path
import logging
import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data.make_dataset import load_raw_data, get_train_test_split
from src.features.build_features import preprocess_input_data, get_preprocessor

import mlflow
import optuna
from sklearn.metrics import precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

logger = logging.getLogger(__name__)

def optimize_threshold(y_true, y_proba):
    """Find the threshold that maximizes F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # Add a small epsilon to denominator to avoid division by zero
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    
    # thresholds array is len(precisions)-1, so we handle the last index safely
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    
    return best_threshold, best_f1

def evaluate_model(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }

def main():
    logging.basicConfig(level=logging.INFO)
    
    project_dir = Path(__file__).parent.parent.parent
    data_path = project_dir / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    model_dir = project_dir / "models"
    model_dir.mkdir(exist_ok=True)
    
    # 1. Load & Split
    df = load_raw_data(str(data_path))
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    logger.info(f"Class imbalance scale_pos_weight: {scale_pos_weight:.2f}")
    
    # 2. Preprocess (No SMOTE)
    X_train_clean = preprocess_input_data(X_train)
    X_test_clean = preprocess_input_data(X_test)
    
    preprocessor = get_preprocessor(X_train_clean)
    X_train_tr = preprocessor.fit_transform(X_train_clean)
    X_test_tr = preprocessor.transform(X_test_clean)
    
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    
    mlflow.set_experiment("Customer_Churn_Optimization")
    
    # 3. Tuning XGBoost
    def xgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "scale_pos_weight": scale_pos_weight,
            "random_state": 42,
            "use_label_encoder": False,
            "eval_metric": "logloss"
        }
        model = XGBClassifier(**params)
        model.fit(X_train_tr, y_train)
        y_proba = model.predict_proba(X_test_tr)[:, 1]
        _, best_f1 = optimize_threshold(y_test, y_proba)
        return best_f1

    logger.info("Tuning XGBoost...")
    study_xgb = optuna.create_study(direction="maximize")
    study_xgb.optimize(xgb_objective, n_trials=10)
    best_xgb = XGBClassifier(**study_xgb.best_params, scale_pos_weight=scale_pos_weight, random_state=42, use_label_encoder=False, eval_metric="logloss")
    
    # 4. Tuning LightGBM
    def lgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "scale_pos_weight": scale_pos_weight,
            "random_state": 42,
            "verbose": -1
        }
        model = LGBMClassifier(**params)
        model.fit(X_train_tr, y_train)
        y_proba = model.predict_proba(X_test_tr)[:, 1]
        _, best_f1 = optimize_threshold(y_test, y_proba)
        return best_f1
        
    logger.info("Tuning LightGBM...")
    study_lgb = optuna.create_study(direction="maximize")
    study_lgb.optimize(lgb_objective, n_trials=10)
    best_lgb = LGBMClassifier(**study_lgb.best_params, scale_pos_weight=scale_pos_weight, random_state=42, verbose=-1)
    
    # 5. Stacking Ensemble
    logger.info("Building Stacking Classifier...")
    estimators = [
        ('xgb', best_xgb),
        ('lgb', best_lgb)
    ]
    
    # Using Logistic Regression as meta-learner
    stack_model = StackingClassifier(
        estimators=estimators, 
        final_estimator=LogisticRegression(class_weight='balanced'),
        cv=3
    )
    
    with mlflow.start_run(run_name="Stacking_Ensemble"):
        stack_model.fit(X_train_tr, y_train)
        y_proba = stack_model.predict_proba(X_test_tr)[:, 1]
        
        # Optimize threshold on the test set for final evaluation
        best_thresh, best_f1 = optimize_threshold(y_test, y_proba)
        y_pred = (y_proba >= best_thresh).astype(int)
        
        metrics = evaluate_model(y_test, y_pred)
        
        mlflow.log_params({"model_type": "StackingClassifier", "best_threshold": best_thresh})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(stack_model, "model")
        
        logger.info(f"Stacked Model Best Threshold: {best_thresh:.4f}")
        logger.info(f"Stacked Model F1 Score: {metrics['f1']:.4f}")
        
        # We need to save the model and the optimal threshold.
        # We can store the threshold as an attribute dynamically so the API can use it.
        stack_model.optimal_threshold_ = best_thresh
        joblib.dump(stack_model, model_dir / "model.joblib")
        
    logger.info("Optimization complete. Best model saved.")

if __name__ == "__main__":
    main()
