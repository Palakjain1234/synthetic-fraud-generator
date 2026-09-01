"""
Validation utilities for synthetic records.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def validate_record(
    record: pd.Series,
    schema: Dict[str, Dict],
    allow_missing: bool = False
) -> Tuple[bool, List[str]]:
    """
    Validate a single record against schema.
    
    Args:
        record: Record as pandas Series
        schema: Schema dict with column names and constraints
        allow_missing: Whether to allow missing values
    
    Returns:
        Tuple of (is_valid, list of validation errors)
    """
    errors = []
    
    # Check for required fields
    if not allow_missing:
        for col in schema.keys():
            if col not in record or pd.isna(record[col]):
                errors.append(f"Missing required field: {col}")
    
    # Check data types and ranges
    for col, constraints in schema.items():
        if col not in record or pd.isna(record[col]):
            continue
            
        value = record[col]
        
        # Type check
        if 'dtype' in constraints:
            expected_dtype = constraints['dtype']
            if expected_dtype == 'numeric':
                if not isinstance(value, (int, float, np.integer, np.floating)):
                    errors.append(f"{col}: expected numeric, got {type(value)}")
            elif expected_dtype == 'categorical':
                if 'categories' in constraints and value not in constraints['categories']:
                    errors.append(f"{col}: value {value} not in allowed categories")
        
        # Range check
        if 'min' in constraints and value < constraints['min']:
            errors.append(f"{col}: value {value} below minimum {constraints['min']}")
        if 'max' in constraints and value > constraints['max']:
            errors.append(f"{col}: value {value} above maximum {constraints['max']}")
    
    is_valid = len(errors) == 0
    return is_valid, errors


def check_feature_consistency(
    record: pd.Series,
    rules: List[Dict]
) -> Tuple[bool, List[str]]:
    """
    Check logical consistency between features.
    
    Args:
        record: Record as pandas Series
        rules: List of consistency rules to check
    
    Returns:
        Tuple of (is_consistent, list of inconsistencies)
    """
    inconsistencies = []
    
    for rule in rules:
        rule_type = rule.get('type')
        
        if rule_type == 'correlation':
            # Check if correlated features have consistent values
            feature_a = rule['feature_a']
            feature_b = rule['feature_b']
            
            if feature_a in record and feature_b in record:
                # Example: device_distinct_emails_8w should be <= total email count
                if rule.get('relation') == 'less_than_or_equal':
                    if record[feature_a] > record[feature_b]:
                        inconsistencies.append(
                            f"{feature_a} ({record[feature_a]}) should be <= {feature_b} ({record[feature_b]})"
                        )
        
        elif rule_type == 'conditional':
            # Check conditional constraints
            condition_field = rule['condition_field']
            condition_value = rule['condition_value']
            target_field = rule['target_field']
            
            if condition_field in record and target_field in record:
                if record[condition_field] == condition_value:
                    # Check target field constraint
                    if 'target_constraint' in rule:
                        constraint = rule['target_constraint']
                        if not eval(f"record['{target_field}'] {constraint}"):
                            inconsistencies.append(
                                f"When {condition_field}={condition_value}, "
                                f"{target_field} should satisfy {constraint}"
                            )
        
        elif rule_type == 'velocity':
            # Check velocity features are consistent (e.g., 6h <= 24h <= 4w)
            fields = rule['fields']
            values = [record[f] for f in fields if f in record]
            
            if len(values) == len(fields):
                if not all(values[i] <= values[i+1] for i in range(len(values)-1)):
                    inconsistencies.append(
                        f"Velocity fields {fields} should be monotonically increasing, got {values}"
                    )
    
    is_consistent = len(inconsistencies) == 0
    return is_consistent, inconsistencies


def get_baf_consistency_rules() -> List[Dict]:
    """
    Get consistency rules specific to BAF dataset features.
    
    Returns:
        List of consistency rules
    """
    rules = [
        {
            'type': 'velocity',
            'fields': ['velocity_6h', 'velocity_24h', 'velocity_4w'],
            'description': 'Velocity counts should increase with time window'
        },
        {
            'type': 'conditional',
            'condition_field': 'phone_home_valid',
            'condition_value': 0,
            'target_field': 'phone_mobile_valid',
            'target_constraint': '>= 0',
            'description': 'If home phone invalid, mobile phone validity should be checked'
        },
        # Add more BAF-specific rules as needed
    ]
    
    return rules


def calculate_novelty_score(
    synthetic_record: np.ndarray,
    real_data: np.ndarray,
    k: int = 5
) -> float:
    """
    Calculate novelty score as minimum distance to k nearest real records.
    
    Args:
        synthetic_record: Synthetic record as numpy array
        real_data: Real data as numpy array (n_samples, n_features)
        k: Number of nearest neighbors to consider
    
    Returns:
        Novelty score (higher = more novel)
    """
    from sklearn.metrics.pairwise import euclidean_distances
    
    # Calculate distances to all real records
    distances = euclidean_distances(
        synthetic_record.reshape(1, -1),
        real_data
    )[0]
    
    # Return average of k smallest distances
    k_smallest = np.partition(distances, k)[:k]
    novelty_score = np.mean(k_smallest)
    
    return novelty_score
