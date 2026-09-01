"""
Validation script for fraud subtype structure.

This addresses the immediate next step: "Run the subtype-structure 
validation test on real BAF data."
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import argparse
import logging

from utils.data_utils import load_baf_dataset, preprocess_features, extract_fraud_subset
from utils.logging_utils import setup_logger
from evaluation.validators import SubtypeStructureValidator


def define_baf_heuristics() -> dict:
    """
    Define heuristic rules for BAF fraud subtypes.
    
    These are weak labels based on domain knowledge about
    typical fraud patterns in BAF features.
    """
    heuristics = {
        'synthetic_identity': {
            'income': lambda x: x < 0.3,  # Normalized low income
            'name_email_similarity': lambda x: x < 0.5,  # Low similarity
        },
        'bust_out': {
            'prev_address_months_count': lambda x: x > 0.6,  # Many previous addresses
            'current_address_months_count': lambda x: x < 0.3,  # Short current tenure
        },
        'new_account_fraud': {
            'days_since_request': lambda x: x < 0.2,  # Very recent
            'velocity_24h': lambda x: x > 0.7,  # High velocity
        },
        'loan_application_fraud': {
            'income': lambda x: (x > 0.7) & (x < 0.9),  # Suspiciously high
            'credit_risk_score': lambda x: x < 0.4,  # Low credit score
        },
        'identity_impersonation': {
            'phone_home_valid': lambda x: x == 0,  # Invalid phone
            'device_fraud_count': lambda x: x > 0.6,  # Device used in fraud before
        }
    }
    
    return heuristics


def main():
    parser = argparse.ArgumentParser(
        description='Validate fraud subtype structure in BAF dataset'
    )
    parser.add_argument(
        '--data-path',
        type=Path,
        required=True,
        help='Path to BAF dataset CSV file'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('experiments/results/subtype_validation'),
        help='Output directory for results'
    )
    parser.add_argument(
        '--variant',
        type=str,
        default='Base',
        choices=['Base', 'I', 'II', 'III', 'IV', 'V'],
        help='BAF dataset variant'
    )
    parser.add_argument(
        '--n-subtypes',
        type=int,
        default=5,
        help='Expected number of fraud subtypes'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        'subtype_validation',
        log_file=args.output_dir / 'validation.log'
    )
    
    logger.info("="*80)
    logger.info("FRAUD SUBTYPE STRUCTURE VALIDATION")
    logger.info("="*80)
    logger.info(f"Dataset: {args.data_path}")
    logger.info(f"Variant: {args.variant}")
    logger.info(f"Expected subtypes: {args.n_subtypes}")
    
    # Load data
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Load and preprocess data")
    logger.info("="*80)
    
    df = load_baf_dataset(args.data_path, variant=args.variant)
    
    # Extract fraud subset only
    fraud_df, non_fraud_df = extract_fraud_subset(df)
    logger.info(f"Focusing on {len(fraud_df)} fraud records for subtype validation")
    
    # Preprocess
    fraud_processed, scaler, metadata = preprocess_features(fraud_df)
    feature_cols = metadata['numeric_cols'] + metadata['categorical_cols']
    
    # Remove target column
    if 'fraud_bool' in feature_cols:
        feature_cols.remove('fraud_bool')
    
    # Generate weak labels from heuristics
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Generate weak labels from heuristics")
    logger.info("="*80)
    
    validator = SubtypeStructureValidator(n_subtypes=args.n_subtypes)
    
    heuristics = define_baf_heuristics()
    weak_labels = validator.generate_weak_labels_from_heuristics(
        fraud_processed[feature_cols],
        heuristics
    )
    
    # Run validation
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Run subtype structure validation")
    logger.info("="*80)
    
    results = validator.validate(
        fraud_processed,
        weak_labels=weak_labels,
        feature_cols=feature_cols
    )
    
    # Print results
    logger.info("\n" + "="*80)
    logger.info("VALIDATION RESULTS")
    logger.info("="*80)
    
    logger.info(f"\nDataset Info:")
    logger.info(f"  Samples: {results['n_samples']}")
    logger.info(f"  Features: {results['n_features']}")
    
    logger.info(f"\nK-Means Clustering:")
    logger.info(f"  Silhouette Score: {results['kmeans']['silhouette']:.4f}")
    logger.info(f"  Best K: {results['kmeans']['best_k']}")
    logger.info(f"  Inertia: {results['kmeans']['inertia']:.2f}")
    
    if 'weak_label_agreement' in results:
        logger.info(f"\nWeak Label Agreement:")
        logger.info(f"  Adjusted Rand Index: {results['weak_label_agreement']['adjusted_rand_index']:.4f}")
    
    logger.info(f"\nPCA Analysis:")
    logger.info(f"  Components for 95% variance: {results['pca']['n_components_95']}")
    logger.info(f"  First 2 components variance: {results['pca']['cumulative_variance'][1]:.2%}")
    
    logger.info(f"\n" + "="*80)
    logger.info(f"OVERALL VALIDATION: {'PASSED' if results['is_valid'] else 'FAILED'}")
    logger.info("="*80)
    
    if results['is_valid']:
        logger.info("\n✓ Fraud data shows meaningful subtype structure")
        logger.info("✓ Proceed with CPAC encoder training")
    else:
        logger.warning("\n⚠ Fraud data does not show clear subtype structure")
        logger.warning("⚠ Consider:")
        logger.warning("  - Adjusting feature selection")
        logger.warning("  - Revising subtype taxonomy")
        logger.warning("  - Using different clustering approach")
    
    # Save results
    import json
    with open(args.output_dir / 'validation_results.json', 'w') as f:
        # Convert numpy types to native Python types for JSON
        json_results = {
            k: v.tolist() if isinstance(v, np.ndarray) else 
               float(v) if isinstance(v, np.floating) else
               int(v) if isinstance(v, np.integer) else v
            for k, v in results.items()
            if k != 'kmeans'  # Skip nested dicts for now
        }
        json.dump(json_results, f, indent=2)
    
    logger.info(f"\nResults saved to {args.output_dir}")
    
    return 0 if results['is_valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
