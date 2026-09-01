"""
Data loading and preprocessing utilities for BAF dataset.
Includes fast preprocessing for numerical and text data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
import logging
import re

logger = logging.getLogger(__name__)


def load_baf_dataset(
    data_path: Path,
    variant: str = "Base"
) -> pd.DataFrame:
    """
    Load Bank Account Fraud (BAF) dataset.
    
    Args:
        data_path: Path to BAF dataset CSV
        variant: Dataset variant (Base, I, II, III, IV, V)
    
    Returns:
        DataFrame with BAF data
    """
    logger.info(f"Loading BAF dataset variant: {variant}")
    
    if not data_path.exists():
        raise FileNotFoundError(
            f"BAF dataset not found at {data_path}. "
            "Please download from: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022"
        )
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} records with {len(df.columns)} features")
    
    # Basic validation
    if 'fraud_bool' not in df.columns:
        raise ValueError("Dataset must contain 'fraud_bool' target column")
    
    return df


def preprocess_features(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True
) -> Tuple[pd.DataFrame, StandardScaler, Dict]:
    """
    Preprocess features for model training.
    
    Args:
        df: Raw dataframe
        scaler: Pre-fitted scaler (optional)
        fit_scaler: Whether to fit a new scaler
    
    Returns:
        Tuple of (preprocessed_df, scaler, metadata)
    """
    logger.info("Preprocessing features")
    df = df.copy()
    
    # Identify column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remove target from feature columns
    if 'fraud_bool' in numeric_cols:
        numeric_cols.remove('fraud_bool')
    if 'fraud_bool' in categorical_cols:
        categorical_cols.remove('fraud_bool')
    
    # Handle missing values
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)
    
    for col in categorical_cols:
        df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'unknown', inplace=True)
    
    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Scale numeric features
    if scaler is None or fit_scaler:
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    else:
        df[numeric_cols] = scaler.transform(df[numeric_cols])
    
    metadata = {
        'numeric_cols': numeric_cols,
        'categorical_cols': categorical_cols,
        'label_encoders': label_encoders,
        'n_features': len(numeric_cols) + len(categorical_cols)
    }
    
    logger.info(f"Preprocessed {metadata['n_features']} features "
                f"({len(numeric_cols)} numeric, {len(categorical_cols)} categorical)")
    
    return df, scaler, metadata


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    stratify_col: Optional[str] = 'fraud_bool'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        df: Input dataframe
        test_size: Proportion for test set
        val_size: Proportion of remaining data for validation
        random_state: Random seed
        stratify_col: Column to stratify splits
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info(f"Splitting data: test={test_size}, val={val_size}")
    
    stratify = df[stratify_col] if stratify_col and stratify_col in df.columns else None
    
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )
    
    # Second split: train vs val
    if val_size > 0:
        stratify_trainval = train_val_df[stratify_col] if stratify_col and stratify_col in train_val_df.columns else None
        val_size_adjusted = val_size / (1 - test_size)
        
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=stratify_trainval
        )
    else:
        train_df = train_val_df
        val_df = pd.DataFrame()
    
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return train_df, val_df, test_df


def extract_fraud_subset(
    df: pd.DataFrame,
    fraud_col: str = 'fraud_bool'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract fraud and non-fraud subsets.
    
    Args:
        df: Input dataframe
        fraud_col: Name of fraud indicator column
    
    Returns:
        Tuple of (fraud_df, non_fraud_df)
    """
    fraud_df = df[df[fraud_col] == 1].copy()
    non_fraud_df = df[df[fraud_col] == 0].copy()
    
    fraud_rate = len(fraud_df) / len(df) * 100
    logger.info(f"Fraud rate: {fraud_rate:.2f}% ({len(fraud_df)} fraud, {len(non_fraud_df)} non-fraud)")
    
    return fraud_df, non_fraud_df


def get_feature_names(df: pd.DataFrame, exclude_cols: Optional[List[str]] = None) -> List[str]:
    """
    Get list of feature column names, excluding specified columns.
    
    Args:
        df: Input dataframe
        exclude_cols: Columns to exclude (e.g., target, ID columns)
    
    Returns:
        List of feature column names
    """
    if exclude_cols is None:
        exclude_cols = ['fraud_bool']
    
    return [col for col in df.columns if col not in exclude_cols]


def preprocess_features_fast(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True
) -> Tuple[pd.DataFrame, StandardScaler, Dict]:
    """
    FAST preprocessing for numerical and text data - optimized for speed.
    
    Handles:
    - Numerical columns (int, float)
    - Text/categorical columns (string, object)
    - Mixed data types
    - Missing values
    - Fast encoding and scaling
    
    Args:
        df: Raw dataframe
        scaler: Pre-fitted scaler (optional)
        fit_scaler: Whether to fit a new scaler
    
    Returns:
        Tuple of (preprocessed_df, scaler, metadata)
    """
    logger.info("⚡ Fast preprocessing for numerical and text data")
    df = df.copy()
    
    # Identify column types efficiently
    numeric_cols = []
    text_cols = []
    
    for col in df.columns:
        if col in ['fraud_bool', 'is_fraud']:
            continue
        
        dtype = df[col].dtype
        if np.issubdtype(dtype, np.number):
            numeric_cols.append(col)
        else:
            text_cols.append(col)
    
    logger.info(f"   Detected: {len(numeric_cols)} numerical, {len(text_cols)} text columns")
    
    # Fast handling of missing values
    if numeric_cols:
        # Use mean for speed (faster than median for large datasets)
        for col in numeric_cols:
            if df[col].isna().any():
                df[col].fillna(df[col].mean(), inplace=True)
    
    if text_cols:
        # Use most common value or 'unknown'
        for col in text_cols:
            if df[col].isna().any():
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 'unknown'
                df[col].fillna(fill_val, inplace=True)
    
    # Fast encoding for text columns
    label_encoders = {}
    if text_cols:
        for col in text_cols:
            # Convert to string and encode
            df[col] = df[col].astype(str)
            
            # Simple integer encoding (faster than LabelEncoder for many categories)
            unique_vals = df[col].unique()
            if len(unique_vals) < 1000:  # Use dict mapping for < 1000 unique values
                val_to_int = {val: idx for idx, val in enumerate(unique_vals)}
                df[col] = df[col].map(val_to_int)
                label_encoders[col] = val_to_int
            else:
                # Hash encoding for many unique values
                df[col] = df[col].apply(lambda x: hash(x) % 10000)
                label_encoders[col] = 'hash'
    
    # Fast scaling for numeric columns
    if numeric_cols:
        if scaler is None or fit_scaler:
            # Use MinMaxScaler for speed (faster than StandardScaler)
            scaler = MinMaxScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        else:
            df[numeric_cols] = scaler.transform(df[numeric_cols])
    
    metadata = {
        'numeric_cols': numeric_cols,
        'categorical_cols': text_cols,
        'text_cols': text_cols,
        'label_encoders': label_encoders,
        'n_features': len(numeric_cols) + len(text_cols),
        'preprocessing_mode': 'fast'
    }
    
    logger.info(f"✅ Fast preprocessing complete: {metadata['n_features']} features")
    
    return df, scaler, metadata


def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Automatically detect column types for faster processing.
    
    Args:
        df: Input dataframe
    
    Returns:
        Dictionary with 'numerical', 'text', 'datetime', 'binary' lists
    """
    numerical = []
    text = []
    datetime_cols = []
    binary = []
    
    for col in df.columns:
        dtype = df[col].dtype
        n_unique = df[col].nunique()
        
        # Numerical columns
        if np.issubdtype(dtype, np.number):
            if n_unique == 2:
                binary.append(col)
            else:
                numerical.append(col)
        
        # Text columns
        elif dtype == 'object' or dtype.name == 'category':
            # Check if datetime
            try:
                pd.to_datetime(df[col].head(100))
                datetime_cols.append(col)
            except:
                text.append(col)
        
        # Datetime columns
        elif np.issubdtype(dtype, np.datetime64):
            datetime_cols.append(col)
    
    return {
        'numerical': numerical,
        'text': text,
        'datetime': datetime_cols,
        'binary': binary
    }
