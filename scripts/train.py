"""
Training script for FraudSynth system.

Trains both Engine A and Engine B on BAF dataset.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import argparse
import logging

from fraud_synth import FraudSynthGenerator
from config import SystemConfig
from utils.data_utils import load_baf_dataset, split_data
from utils.logging_utils import setup_logger


def main():
    parser = argparse.ArgumentParser(
        description='Train FraudSynth synthetic fraud data generator'
    )
    parser.add_argument(
        '--data-path',
        type=Path,
        required=True,
        help='Path to BAF dataset CSV file'
    )
    parser.add_argument(
        '--model-dir',
        type=Path,
        default=Path('models/fraud_synth'),
        help='Directory to save trained models'
    )
    parser.add_argument(
        '--config',
        type=Path,
        help='Path to config JSON file (optional)'
    )
    parser.add_argument(
        '--epochs-cpac',
        type=int,
        default=100,
        help='Training epochs for CPAC encoder'
    )
    parser.add_argument(
        '--epochs-wgan',
        type=int,
        default=200,
        help='Training epochs for WGAN-GP'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=256,
        help='Training batch size'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device for training'
    )
    
    args = parser.parse_args()
    
    # Load or create config
    if args.config:
        config = SystemConfig.load(args.config)
    else:
        config = SystemConfig()
    
    # Setup logging
    args.model_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        'train',
        log_file=args.model_dir / 'training.log'
    )
    
    logger.info("="*80)
    logger.info("FRAUDSYNTH TRAINING")
    logger.info("="*80)
    logger.info(f"Data: {args.data_path}")
    logger.info(f"Model dir: {args.model_dir}")
    logger.info(f"Device: {args.device}")
    logger.info(f"CPAC epochs: {args.epochs_cpac}")
    logger.info(f"WGAN epochs: {args.epochs_wgan}")
    logger.info(f"Batch size: {args.batch_size}")
    
    # Load data
    logger.info("\n" + "="*80)
    logger.info("Loading data")
    logger.info("="*80)
    
    df = load_baf_dataset(args.data_path)
    
    # Split data
    train_df, val_df, test_df = split_data(
        df,
        test_size=config.data.test_split,
        val_size=config.data.val_split,
        random_state=config.data.random_seed
    )
    
    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Initialize generator
    logger.info("\n" + "="*80)
    logger.info("Initializing FraudSynth")
    logger.info("="*80)
    
    generator = FraudSynthGenerator(
        config=config,
        model_dir=args.model_dir,
        device=args.device
    )
    
    # Train
    logger.info("\n" + "="*80)
    logger.info("Starting training")
    logger.info("="*80)
    
    try:
        generator.train(
            training_data=train_df,
            epochs_cpac=args.epochs_cpac,
            epochs_wgan=args.epochs_wgan,
            batch_size=args.batch_size
        )
        
        # Save models
        logger.info("\n" + "="*80)
        logger.info("Saving models")
        logger.info("="*80)
        
        generator.save(args.model_dir)
        
        logger.info("\n" + "="*80)
        logger.info("TRAINING COMPLETE")
        logger.info("="*80)
        logger.info(f"Models saved to {args.model_dir}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
