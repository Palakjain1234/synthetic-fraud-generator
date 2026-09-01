"""
CTGAN Baseline Implementation

This is a simple CTGAN implementation for comparison purposes.
According to your problem statement, CTGAN fails to preserve behavioral
signals and has poor cluster separation - this baseline demonstrates that.

Use this ONLY for comparison with FraudSynth, not as the main approach.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import argparse
from utils.data_utils import load_baf_dataset, split_data
from utils.logging_utils import setup_logger

def main():
    parser = argparse.ArgumentParser(
        description='Train CTGAN baseline on BAF dataset'
    )
    parser.add_argument(
        '--data-path',
        type=Path,
        required=True,
        help='Path to BAF dataset CSV'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('data/synthetic/ctgan_baseline'),
        help='Output directory'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=300,
        help='Training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=500,
        help='Batch size'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1000,
        help='Number of synthetic samples to generate'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        'ctgan_baseline',
        log_file=args.output_dir / 'training.log'
    )
    
    logger.info("="*80)
    logger.info("CTGAN Baseline Training")
    logger.info("="*80)
    logger.info(f"Note: This is a BASELINE for comparison")
    logger.info(f"Your problem statement says CTGAN fails to preserve")
    logger.info(f"behavioral signals - this demonstrates that limitation")
    logger.info("="*80)
    
    # Load data
    logger.info("\n[1/5] Loading dataset...")
    df = load_baf_dataset(args.data_path)
    
    # Get fraud only
    fraud_df = df[df['fraud_bool'] == 1].copy()
    logger.info(f"Fraud records: {len(fraud_df):,}")
    logger.info(f"Fraud rate: {len(fraud_df)/len(df)*100:.2f}%")
    
    # Check if SDV is installed
    try:
        from sdv.single_table import CTGANSynthesizer
        from sdv.metadata import SingleTableMetadata
    except ImportError:
        logger.error("\nSDV library not installed!")
        logger.error("Install with: pip install sdv")
        return 1
    
    # Prepare data
    logger.info("\n[2/5] Preparing data...")
    # Drop fraud_bool for synthesis (we know all are fraud)
    fraud_features = fraud_df.drop('fraud_bool', axis=1)
    logger.info(f"Features: {len(fraud_features.columns)}")
    
    # Create metadata
    logger.info("\n[3/5] Creating metadata...")
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(fraud_features)
    logger.info("Metadata created")
    
    # Train CTGAN
    logger.info("\n[4/5] Training CTGAN...")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info("This may take 30-60 minutes...")
    
    synthesizer = CTGANSynthesizer(
        metadata,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=True
    )
    
    synthesizer.fit(fraud_features)
    logger.info("Training complete")
    
    # Save model
    model_path = args.output_dir / 'ctgan_model.pkl'
    synthesizer.save(str(model_path))
    logger.info(f"Model saved to {model_path}")
    
    # Generate synthetic data
    logger.info("\n[5/5] Generating synthetic data...")
    logger.info(f"Generating {args.num_samples} samples...")
    
    synthetic = synthesizer.sample(num_rows=args.num_samples)
    
    # Add fraud_bool back
    synthetic['fraud_bool'] = 1
    
    # Save
    output_path = args.output_dir / 'synthetic_fraud.csv'
    synthetic.to_csv(output_path, index=False)
    logger.info(f"Synthetic data saved to {output_path}")
    
    # Basic statistics
    logger.info("\n" + "="*80)
    logger.info("Generation Summary")
    logger.info("="*80)
    logger.info(f"Generated: {len(synthetic)} synthetic fraud records")
    logger.info(f"Features: {len(synthetic.columns)}")
    logger.info(f"\nSample record:")
    logger.info(synthetic.iloc[0].to_string())
    
    logger.info("\n" + "="*80)
    logger.info("IMPORTANT NOTES")
    logger.info("="*80)
    logger.info("This is a BASELINE implementation.")
    logger.info("According to your problem statement, CTGAN:")
    logger.info("  ❌ Loses behavioral signals (velocity patterns)")
    logger.info("  ❌ Has poor cluster separation (all fraud looks same)")
    logger.info("  ❌ Cannot start from partial input")
    logger.info("  ❌ No subtype awareness")
    logger.info("\nUse this ONLY for comparison with FraudSynth!")
    logger.info("FraudSynth solves these limitations.")
    logger.info("="*80)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
