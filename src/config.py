"""
Configuration management for fraud synthetic data generator.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import json


@dataclass
class FraudSubtype:
    """Definition of a fraud subtype."""
    name: str
    description: str
    key_features: List[str]
    heuristic_rules: Optional[Dict[str, Any]] = None


@dataclass
class EngineAConfig:
    """Configuration for Engine A (Row Completion)."""
    model_name: str = "be_great"
    model_path: Optional[Path] = None
    temperature: float = 0.7
    max_retries: int = 3
    consistency_check: bool = True
    
    
@dataclass
class EngineB_EncoderConfig:
    """Configuration for Engine B Encoder (CPAC-extended)."""
    latent_dim: int = 64
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    num_prototypes: int = 6  # 5 fraud subtypes + 1 non-fraud
    attention_heads: int = 4
    dropout: float = 0.2
    learning_rate: float = 1e-4
    beta_reconstruction: float = 1.0
    beta_adversarial: float = 0.1
    beta_prototype: float = 0.5


@dataclass
class EngineB_GeneratorConfig:
    """Configuration for Engine B Generator (Conditional WGAN-GP)."""
    latent_dim: int = 64
    noise_dim: int = 128
    hidden_dims: List[int] = field(default_factory=lambda: [256, 512, 256])
    critic_iterations: int = 5
    lambda_gp: float = 10.0
    learning_rate_g: float = 1e-4
    learning_rate_d: float = 1e-4
    batch_size: int = 256


@dataclass
class QualityControlConfig:
    """Configuration for quality control filters."""
    realism_threshold: float = 0.5
    novelty_min_distance: float = 0.05
    novelty_max_distance: float = 0.95
    taxonomy_confidence: float = 0.6
    

@dataclass
class DataConfig:
    """Configuration for data processing."""
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    dataset_name: str = "BAF"
    test_split: float = 0.2
    val_split: float = 0.1
    random_seed: int = 42
    

@dataclass
class SystemConfig:
    """Overall system configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    engine_a: EngineAConfig = field(default_factory=EngineAConfig)
    encoder: EngineB_EncoderConfig = field(default_factory=EngineB_EncoderConfig)
    generator: EngineB_GeneratorConfig = field(default_factory=EngineB_GeneratorConfig)
    quality_control: QualityControlConfig = field(default_factory=QualityControlConfig)
    model_dir: Path = Path("models")
    experiment_dir: Path = Path("experiments")
    
    # Fraud subtypes taxonomy
    fraud_subtypes: List[FraudSubtype] = field(default_factory=lambda: [
        FraudSubtype(
            name="synthetic_identity",
            description="Synthetic identity fraud using fabricated or combined credentials",
            key_features=["income", "name_email_similarity", "device_distinct_emails_8w"]
        ),
        FraudSubtype(
            name="bust_out",
            description="Bust-out fraud with initial good behavior followed by maxing out credit",
            key_features=["prev_address_months_count", "current_address_months_count", "intended_balcon_amount"]
        ),
        FraudSubtype(
            name="new_account_fraud",
            description="Fraud during account opening/onboarding",
            key_features=["days_since_request", "velocity_6h", "velocity_24h"]
        ),
        FraudSubtype(
            name="loan_application_fraud",
            description="Fraudulent loan/credit applications",
            key_features=["income", "employment_status", "credit_risk_score"]
        ),
        FraudSubtype(
            name="identity_impersonation",
            description="Identity theft and impersonation at signup",
            key_features=["name_email_similarity", "phone_home_valid", "device_fraud_count"]
        )
    ])
    
    def save(self, path: Path):
        """Save configuration to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self._to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> 'SystemConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls._from_dict(config_dict)
    
    def _to_dict(self) -> dict:
        """Convert config to dictionary."""
        # Simplified serialization - would need proper implementation
        return {
            "data": self.data.__dict__,
            "engine_a": self.engine_a.__dict__,
            "encoder": self.encoder.__dict__,
            "generator": self.generator.__dict__,
            "quality_control": self.quality_control.__dict__,
        }
    
    @classmethod
    def _from_dict(cls, config_dict: dict) -> 'SystemConfig':
        """Create config from dictionary."""
        # Simplified deserialization - would need proper implementation
        return cls()


# Default configuration instance
DEFAULT_CONFIG = SystemConfig()
