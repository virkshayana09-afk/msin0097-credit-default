"""Data preparation module for credit default classification.

Implements leakage-safe data loading, splitting, and preprocessing pipelines.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


def load_data(path):
    """Load credit default dataset.
    
    Parameters
    ----------
    path : str or Path
        Path to credit_default.csv
        
    Returns
    -------
    pd.DataFrame
        Loaded dataset
    """
    df = pd.read_csv(path)
    return df


def split_data(df, target, test_size=0.2, val_size=0.2, random_state=42):
    """Split data into train/validation/test sets with stratification.
    
    This function implements a leakage-safe split by:
    1. Separating target from features
    2. Splitting into train + temp (60/40)
    3. Splitting temp into validation and test (50/50)
    4. All splits stratified on target to maintain class distribution
    
    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with target column
    target : str
        Name of target column
    test_size : float, default=0.2
        Fraction of data for test (e.g., 0.2 = 20%)
    val_size : float, default=0.2
        Fraction of data for validation (e.g., 0.2 = 20%)
        Note: Must satisfy val_size / (1 - test_size) <= 1.0
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    dict
        Dictionary with keys: X_train, X_val, X_test, y_train, y_val, y_test
        Also includes 'indices' dict with train_idx, val_idx, test_idx for validation
    """
    # Validate inputs
    if val_size + test_size >= 1.0:
        raise ValueError(f"val_size + test_size must be < 1.0, got {val_size + test_size}")
    
    # Extract target
    y = df[target]
    X = df.drop(columns=[target])
    
    # First split: train (60%) vs temp (40%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=y
    )
    
    # Second split: validation and test (50/50 of temp)
    # Adjust val_size relative to temp: val_size / (val_size + test_size) = proportion of temp
    val_prop = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=1 - val_prop,
        random_state=random_state,
        stratify=y_temp
    )
    
    # Store indices for validation
    indices = {
        'train_idx': X_train.index.tolist(),
        'val_idx': X_val.index.tolist(),
        'test_idx': X_test.index.tolist(),
    }
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'indices': indices,
    }


def build_preprocessor(X, categorical_features=None, numeric_features=None):
    """Build a preprocessing pipeline using ColumnTransformer.
    
    Preprocessing strategy:
    - Categorical features: SimpleImputer (most_frequent) + OneHotEncoder (sparse_output=False)
    - Numeric features: SimpleImputer (mean) + StandardScaler
    
    This function must be fit on TRAIN data only to prevent leakage.
    
    Parameters
    ----------
    X : pd.DataFrame
        Training data (used to infer column types if not provided)
    categorical_features : list, optional
        List of categorical column names. If None, will try to infer from X dtypes.
    numeric_features : list, optional
        List of numeric column names. If None, will infer as all numeric columns
        not already in categorical_features.
        
    Returns
    -------
    sklearn.compose.ColumnTransformer
        Fitted preprocessor ready to transform train/val/test data
    """
    if categorical_features is None:
        categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    if numeric_features is None:
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove ID if present
    if 'ID' in numeric_features:
        numeric_features.remove('ID')
    
    # Define transformers
    numeric_transformer = pipeline_numeric = __build_numeric_pipeline()
    categorical_transformer = __build_categorical_pipeline()
    
    # Combine into ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='drop',  # Drop any columns not explicitly listed (e.g., ID)
        verbose=False
    )
    
    return preprocessor


def __build_numeric_pipeline():
    """Build numeric feature pipeline: imputation + scaling."""
    from sklearn.pipeline import Pipeline as SKPipeline
    return SKPipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
    ])


def __build_categorical_pipeline():
    """Build categorical feature pipeline: imputation + one-hot encoding."""
    from sklearn.pipeline import Pipeline as SKPipeline
    return SKPipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore')),
    ])
