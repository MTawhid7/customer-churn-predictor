import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def load_raw_data(data_path: str) -> pd.DataFrame:
    """Load raw data from csv."""
    try:
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

def get_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split data into train and test sets."""
    logger.info(f"Splitting data with test_size={test_size}")
    
    # Separate features and target
    if 'Churn' not in df.columns:
        raise ValueError("Target column 'Churn' not found in dataset")
        
    X = df.drop('Churn', axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Setup basic logging
    logging.basicConfig(level=logging.INFO)
    data_path = Path(__file__).parent.parent.parent / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = load_raw_data(str(data_path))
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
