"""
Main FraudSynth system integrator.

Combines Engine A (row completion) and Engine B (population expansion)
with quality control to generate realistic synthetic fraud data.
"""
import torch
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from pathlib import Path
from dataclasses import dataclass
import logging

from .config import SystemConfig
from .engine_a import RowCompletionEngine, GReaTRowCompletion
from .engine_b import PopulationGenerator, CPACEncoder, ConditionalWGAN_GP
from .quality_control import QualityControlPipeline
from .utils import setup_logger, preprocess_features

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of synthetic data generation."""
    seed_record: pd.DataFrame
    population_df: pd.DataFrame
    metadata: Dict[str, Any]
    qc_stats: Dict[str, Any]


class FraudSynthGenerator:
    """
    Complete fraud synthetic data generation system.
    
    Usage:
        generator = FraudSynthGenerator(config)
        generator.train(training_data)
        result = generator.generate(seed={'account_id': 'A123'}, population_size=100)
    """
    
    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        model_dir: Optional[Path] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize FraudSynth generator.
        
        Args:
            config: System configuration
            model_dir: Directory for model checkpoints
            device: Device for computation
        """
        self.config = config or SystemConfig()
        self.model_dir = model_dir or self.config.model_dir
        self.device = device
        
        # Components (initialized during training or loading)
        self.engine_a: Optional[RowCompletionEngine] = None
        self.engine_b: Optional[PopulationGenerator] = None
        self.qc_pipeline: Optional[QualityControlPipeline] = None
        
        # Data preprocessing
        self.scaler = None
        self.metadata = None
        self.feature_names = None
        
        # Setup logging
        setup_logger(
            'fraud_synth',
            log_file=self.model_dir / 'fraud_synth.log'
        )
        
        logger.info(f"Initialized FraudSynth (device={device})")
    
    def train(
        self,
        training_data: pd.DataFrame,
        epochs_cpac: int = 100,
        epochs_wgan: int = 200,
        batch_size: int = 256
    ):
        """
        Train all components of the system.
        
        Args:
            training_data: Training dataframe with fraud labels
            epochs_cpac: Training epochs for CPAC encoder
            epochs_wgan: Training epochs for WGAN-GP
            batch_size: Training batch size
        """
        logger.info("Starting FraudSynth training pipeline")
        
        # Preprocess data
        logger.info("Preprocessing data")
        processed_data, self.scaler, self.metadata = preprocess_features(
            training_data
        )
        self.feature_names = self.metadata['numeric_cols'] + self.metadata['categorical_cols']
        
        # Train Engine A (Row Completion)
        logger.info("Training Engine A (Row Completion)")
        self.engine_a = GReaTRowCompletion(
            llm_model=self.config.engine_a.model_name,
            batch_size=batch_size
        )
        
        fraud_data = processed_data[processed_data['fraud_bool'] == 1]
        engine_a_data = fraud_data.drop('fraud_bool', axis=1)
        self.engine_a.train(engine_a_data)
        
        # Train Engine B - Part 1: CPAC Encoder
        logger.info("Training CPAC Encoder")
        input_dim = len(self.feature_names)
        
        cpac_encoder = CPACEncoder(
            input_dim=input_dim,
            latent_dim=self.config.encoder.latent_dim,
            hidden_dims=self.config.encoder.hidden_dims,
            num_prototypes=self.config.encoder.num_prototypes,
            attention_heads=self.config.encoder.attention_heads,
            dropout=self.config.encoder.dropout
        )
        
        # Train CPAC (implementation simplified - would need full training loop)
        self._train_cpac_encoder(
            cpac_encoder,
            processed_data.drop('fraud_bool', axis=1).values,
            epochs=epochs_cpac,
            batch_size=batch_size
        )
        
        # Train Engine B - Part 2: Conditional WGAN-GP
        logger.info("Training Conditional WGAN-GP")
        wgan_gp = ConditionalWGAN_GP(
            noise_dim=self.config.generator.noise_dim,
            latent_dim=self.config.encoder.latent_dim,
            num_subtypes=self.config.encoder.num_prototypes,
            generator_hidden=self.config.generator.hidden_dims,
            lr_g=self.config.generator.learning_rate_g,
            lr_c=self.config.generator.learning_rate_d,
            lambda_gp=self.config.generator.lambda_gp,
            critic_iterations=self.config.generator.critic_iterations,
            device=self.device
        )
        
        # Train WGAN-GP (implementation simplified)
        self._train_wgan_gp(
            wgan_gp,
            cpac_encoder,
            processed_data.drop('fraud_bool', axis=1).values,
            epochs=epochs_wgan,
            batch_size=batch_size
        )
        
        # Initialize Engine B (Population Generator)
        self.engine_b = PopulationGenerator(
            cpac_encoder=cpac_encoder,
            wgan_gp=wgan_gp,
            device=self.device
        )
        
        # Initialize Quality Control Pipeline
        self._init_qc_pipeline(processed_data)
        
        logger.info("FraudSynth training complete")
    
    def generate(
        self,
        seed: Dict[str, Any],
        population_size: int = 100,
        fraud_subtype: Optional[str] = None,
        apply_qc: bool = True
    ) -> GenerationResult:
        """
        Generate synthetic fraud data from seed.
        
        Args:
            seed: Partial record with 2-3 known fields
            population_size: Number of synthetic records to generate
            fraud_subtype: Target fraud subtype name (optional)
            apply_qc: Whether to apply quality control filters
        
        Returns:
            GenerationResult with seed record, population, and metadata
        """
        if self.engine_a is None or self.engine_b is None:
            raise ValueError("Model not trained. Call train() or load() first.")
        
        logger.info(f"Generating population of {population_size} from seed: {seed}")
        
        # Stage 1: Complete row using Engine A
        completed_row_df = self.engine_a.complete_row(
            partial_row=seed,
            num_samples=1,
            temperature=self.config.engine_a.temperature
        )
        
        # Convert to tensor
        completed_row_tensor = torch.tensor(
            completed_row_df.values,
            dtype=torch.float32
        )
        
        # Stage 2: Generate population using Engine B
        # Map subtype name to index if provided
        target_subtype_idx = None
        if fraud_subtype:
            target_subtype_idx = self._get_subtype_index(fraud_subtype)
        
        synthetic_population, pop_metadata = self.engine_b.generate_population(
            seed_record=completed_row_tensor,
            population_size=population_size,
            target_subtype=target_subtype_idx,
            include_seed=False
        )
        
        # Convert to numpy
        synthetic_np = synthetic_population.cpu().detach().numpy()
        
        # Stage 3: Quality control
        qc_stats = {}
        if apply_qc and self.qc_pipeline:
            synthetic_np, qc_stats = self.qc_pipeline.filter(
                synthetic_np,
                target_subtype=pop_metadata['target_subtype'],
                feature_names=self.feature_names
            )
            logger.info(f"After QC: {len(synthetic_np)} records remain")
        
        # Convert to DataFrame
        population_df = pd.DataFrame(synthetic_np, columns=self.feature_names)
        
        # Create result
        result = GenerationResult(
            seed_record=completed_row_df,
            population_df=population_df,
            metadata={
                'seed': seed,
                'population_size_requested': population_size,
                'population_size_generated': len(population_df),
                'fraud_subtype': fraud_subtype,
                **pop_metadata
            },
            qc_stats=qc_stats
        )
        
        return result
    
    def _get_subtype_index(self, subtype_name: str) -> int:
        """Map subtype name to index."""
        for i, subtype in enumerate(self.config.fraud_subtypes):
            if subtype.name == subtype_name:
                return i
        raise ValueError(f"Unknown subtype: {subtype_name}")
    
    def _train_cpac_encoder(
        self,
        encoder: CPACEncoder,
        data: np.ndarray,
        epochs: int,
        batch_size: int
    ):
        """Train CPAC encoder (simplified implementation)."""
        from .engine_b.cpac_encoder import CPACLoss
        
        encoder = encoder.to(self.device)
        optimizer = torch.optim.Adam(
            encoder.parameters(),
            lr=self.config.encoder.learning_rate
        )
        loss_fn = CPACLoss(
            beta_reconstruction=self.config.encoder.beta_reconstruction,
            beta_prototype=self.config.encoder.beta_prototype
        )
        
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(data, dtype=torch.float32)
        )
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        
        for epoch in range(epochs):
            for batch_idx, (batch_data,) in enumerate(dataloader):
                batch_data = batch_data.to(self.device)
                
                optimizer.zero_grad()
                recon, latent, attn_weights, subtype_logits = encoder(batch_data)
                
                loss, loss_dict = loss_fn(
                    batch_data, recon, attn_weights, subtype_logits
                )
                
                loss.backward()
                optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss_dict['total']:.4f}")
    
    def _train_wgan_gp(
        self,
        wgan: ConditionalWGAN_GP,
        encoder: CPACEncoder,
        data: np.ndarray,
        epochs: int,
        batch_size: int
    ):
        """Train WGAN-GP in latent space (simplified implementation)."""
        encoder.eval()
        
        # Encode data to latent space
        with torch.no_grad():
            data_tensor = torch.tensor(data, dtype=torch.float32).to(self.device)
            latent_data = encoder.encode(data_tensor)
            subtype_indices, _ = encoder.get_subtype_assignment(data_tensor)
        
        dataset = torch.utils.data.TensorDataset(latent_data, subtype_indices)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        
        for epoch in range(epochs):
            for batch_idx, (latent_batch, condition_batch) in enumerate(dataloader):
                critic_loss, gen_loss = wgan.train_step(latent_batch, condition_batch)
            
            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"C_loss: {critic_loss:.4f}, G_loss: {gen_loss:.4f}"
                )
    
    def _init_qc_pipeline(self, training_data: pd.DataFrame):
        """Initialize quality control pipeline."""
        from .quality_control import RealismFilter, NoveltyFilter, TaxonomyFilter
        
        # Prepare data
        X = training_data.drop('fraud_bool', axis=1).values
        y = np.zeros(len(X))  # Placeholder subtype labels
        
        # Initialize filters
        realism_filter = RealismFilter(
            threshold=self.config.quality_control.realism_threshold
        )
        realism_filter.fit(X, y)
        
        novelty_filter = NoveltyFilter(
            min_distance=self.config.quality_control.novelty_min_distance,
            max_distance=self.config.quality_control.novelty_max_distance
        )
        novelty_filter.fit(X)
        
        # Build subtype rules from config
        subtype_rules = {}
        for i, subtype in enumerate(self.config.fraud_subtypes):
            subtype_rules[i] = {
                'name': subtype.name,
                'key_features': subtype.key_features
            }
        
        taxonomy_filter = TaxonomyFilter(
            subtype_rules=subtype_rules,
            confidence_threshold=self.config.quality_control.taxonomy_confidence
        )
        
        self.qc_pipeline = QualityControlPipeline(
            realism_filter, novelty_filter, taxonomy_filter
        )
    
    def save(self, path: Optional[Path] = None):
        """Save trained models."""
        save_path = path or self.model_dir
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.engine_a:
            self.engine_a.save(save_path / "engine_a")
        
        if self.engine_b:
            self.engine_b.save(save_path / "engine_b")
        
        # Save config and metadata
        self.config.save(save_path / "config.json")
        
        logger.info(f"Models saved to {save_path}")
    
    def load(self, path: Optional[Path] = None):
        """Load trained models."""
        load_path = path or self.model_dir
        
        if not load_path.exists():
            raise FileNotFoundError(f"Model directory not found: {load_path}")
        
        # Load config
        self.config = SystemConfig.load(load_path / "config.json")
        
        # Load Engine A
        self.engine_a = GReaTRowCompletion()
        self.engine_a.load(load_path / "engine_a")
        
        # Load Engine B components would go here
        
        logger.info(f"Models loaded from {load_path}")
