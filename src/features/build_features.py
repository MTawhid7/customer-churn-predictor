import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
import logging

logger = logging.getLogger(__name__)

def preprocess_input_data(X: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning and feature engineering before sklearn pipelines."""
    X = X.copy()
    if 'customerID' in X.columns:
        X = X.drop('customerID', axis=1)
        
    # Convert TotalCharges to numeric, coerce errors to NaN
    if 'TotalCharges' in X.columns:
        X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
        # Fill missing TotalCharges with 0 (since it usually means tenure=0)
        X['TotalCharges'] = X['TotalCharges'].fillna(0)
        
    # Feature Engineering
    if 'tenure' in X.columns and 'TotalCharges' in X.columns:
        # Average Monthly Charges (avoid div by zero)
        X['Average_Monthly_Charges'] = np.where(X['tenure'] == 0, X['MonthlyCharges'], X['TotalCharges'] / X['tenure'])
        
        # Tenure cohorts
        X['Tenure_Cohort'] = pd.cut(X['tenure'], bins=[-1, 12, 24, 48, 60, 100], labels=['0-12', '12-24', '24-48', '48-60', '60+']).astype(str)
        
    # Count of additional services opted
    services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    services_in_df = [s for s in services if s in X.columns]
    if services_in_df:
        X['Total_Services_Opted'] = (X[services_in_df] == 'Yes').sum(axis=1)

    return X

def get_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Create and return a fitted ColumnTransformer for scaling and encoding."""
    # Define column groups
    base_numeric = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Average_Monthly_Charges', 'Total_Services_Opted']
    numeric_features = [col for col in base_numeric if col in X_train.columns]
    
    # Categorical features are all non-numeric columns except customerID
    categorical_features = [col for col in X_train.columns if col not in numeric_features]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='if_binary'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    return preprocessor

def apply_smote(X_train_transformed: np.ndarray, y_train: pd.Series, random_state: int = 42):
    """Apply SMOTE to balance the training classes."""
    logger.info("Applying SMOTE...")
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train_transformed, y_train)
    return X_resampled, y_resampled
