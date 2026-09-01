"""
FraudSynth: Subtype-Aware Synthetic Fraud Data Generation

A dual-engine system for generating realistic, behaviorally-faithful 
synthetic fraud records with fraud subtype awareness.
"""

__version__ = "0.1.0"
__author__ = "FraudSynth Team"

from .fraud_synth import FraudSynthGenerator, GenerationResult
from .config import SystemConfig

__all__ = [
    'FraudSynthGenerator',
    'GenerationResult',
    'SystemConfig'
]
