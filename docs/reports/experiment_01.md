# Experiment 01 - Baseline Synthetic Fraud Generator

## Version
v0.1

## Objective
Build the first end-to-end synthetic fraud generation pipeline using the IEEE-CIS Fraud Detection dataset.

## Dataset
- IEEE-CIS Fraud Detection
- train_transaction.csv
- train_identity.csv

## Pipeline

IEEE Dataset
      ↓
Data Preprocessing
      ↓
AutoEncoder
      ↓
Conditional WGAN-GP
      ↓
Synthetic Fraud Generation
      ↓
PCA Evaluation

## Models

AutoEncoder

Conditional WGAN-GP

## Outputs

- Synthetic Fraud Dataset
- PCA Visualization
- Feature Distribution Comparison

## Current Limitations

- Vanilla AutoEncoder
- Limited evaluation metrics
- Generator requires improvement

## Next Experiment

Replace the vanilla AutoEncoder with a Denoising AutoEncoder.