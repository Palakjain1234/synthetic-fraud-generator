"""
Population generator that combines CPAC encoder and Conditional WGAN-GP.

Takes a completed seed record and generates a population of synthetic records
spanning the fraud subtype and closely related subtypes.
"""
import torch
import pandas as pd
import numpy as np
from typing import Optional, List, Tuple
from pathlib import Path
import logging

from .cpac_encoder import CPACEncoder
from .conditional_wgan import ConditionalWGAN_GP

logger = logging.getLogger(__name__)


class PopulationGenerator:
    """
    Population generator using CPAC encoder + Conditional WGAN-GP.
    
    Workflow:
    1. Encode seed record to latent space
    2. Determine fraud subtype via CPAC encoder
    3. Generate population in latent space using conditional WGAN-GP
    4. Decode to feature space
    """
    
    def __init__(
        self,
        cpac_encoder: CPACEncoder,
        wgan_gp: ConditionalWGAN_GP,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize population generator.
        
        Args:
            cpac_encoder: Trained CPAC encoder
            wgan_gp: Trained conditional WGAN-GP
            device: Device to use
        """
        self.encoder = cpac_encoder.to(device)
        self.wgan = wgan_gp
        self.device = device
        
        logger.info("Initialized Population Generator")
    
    def generate_population(
        self,
        seed_record: torch.Tensor,
        population_size: int,
        target_subtype: Optional[int] = None,
        include_seed: bool = True,
        subtype_blend: Optional[Tuple[int, int, float]] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate a population of synthetic records from seed.
        
        Args:
            seed_record: Seed record tensor (1, input_dim) or (input_dim,)
            population_size: Number of synthetic records to generate
            target_subtype: Target fraud subtype (if None, inferred from seed)
            include_seed: Whether to include seed in returned population
            subtype_blend: Optional tuple (subtype_a, subtype_b, alpha) for blending
        
        Returns:
            Tuple of (synthetic_population_tensor, metadata_dict)
        """
        self.encoder.eval()
        
        if seed_record.dim() == 1:
            seed_record = seed_record.unsqueeze(0)
        
        seed_record = seed_record.to(self.device)
        
        # Encode seed to latent space
        with torch.no_grad():
            seed_latent = self.encoder.encode(seed_record)
            
            # Determine subtype if not specified
            if target_subtype is None:
                subtype_idx, confidence = self.encoder.get_subtype_assignment(seed_record)
                target_subtype = subtype_idx.item()
                logger.info(f"Inferred subtype: {target_subtype} (confidence: {confidence.item():.3f})")
            else:
                confidence = torch.tensor([1.0])
        
        # Generate population in latent space
        if subtype_blend is not None:
            # Blended generation between two subtypes
            subtype_a, subtype_b, alpha = subtype_blend
            synthetic_latent = self._generate_blended(
                subtype_a, subtype_b, alpha, population_size
            )
        else:
            # Standard generation for single subtype
            condition = torch.tensor([target_subtype], device=self.device)
            synthetic_latent = self.wgan.generate(condition, population_size)
        
        # Decode to feature space
        with torch.no_grad():
            synthetic_features = self.encoder.decode(synthetic_latent)
        
        # Include seed if requested
        if include_seed:
            synthetic_features = torch.cat([seed_record, synthetic_features], dim=0)
        
        metadata = {
            'target_subtype': target_subtype,
            'subtype_confidence': confidence.item(),
            'population_size': population_size,
            'includes_seed': include_seed,
            'subtype_blend': subtype_blend
        }
        
        logger.info(f"Generated population of {len(synthetic_features)} records")
        
        return synthetic_features, metadata
    
    def _generate_blended(
        self,
        subtype_a: int,
        subtype_b: int,
        alpha: float,
        num_samples: int
    ) -> torch.Tensor:
        """
        Generate samples by blending two subtype conditions.
        
        Args:
            subtype_a: First subtype index
            subtype_b: Second subtype index
            alpha: Blending weight (0 = all A, 1 = all B)
            num_samples: Number of samples to generate
        
        Returns:
            Blended latent representations
        """
        # Generate from both subtypes
        condition_a = torch.tensor([subtype_a], device=self.device)
        condition_b = torch.tensor([subtype_b], device=self.device)
        
        latent_a = self.wgan.generate(condition_a, num_samples)
        latent_b = self.wgan.generate(condition_b, num_samples)
        
        # Blend in latent space
        blended = (1 - alpha) * latent_a + alpha * latent_b
        
        return blended
    
    def generate_diverse_population(
        self,
        seed_record: torch.Tensor,
        total_size: int,
        primary_subtype: Optional[int] = None,
        related_subtypes: Optional[List[int]] = None,
        diversity_ratio: float = 0.3
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate diverse population spanning primary and related subtypes.
        
        Args:
            seed_record: Seed record
            total_size: Total population size
            primary_subtype: Primary fraud subtype
            related_subtypes: List of related subtypes to include
            diversity_ratio: Proportion of samples from related subtypes
        
        Returns:
            Tuple of (diverse_population, metadata)
        """
        # Determine primary subtype
        if primary_subtype is None:
            with torch.no_grad():
                subtype_idx, _ = self.encoder.get_subtype_assignment(
                    seed_record.unsqueeze(0).to(self.device)
                )
                primary_subtype = subtype_idx.item()
        
        # Calculate split
        primary_size = int(total_size * (1 - diversity_ratio))
        diverse_size = total_size - primary_size
        
        # Generate primary subtype population
        primary_pop, _ = self.generate_population(
            seed_record,
            population_size=primary_size,
            target_subtype=primary_subtype,
            include_seed=True
        )
        
        # Generate diverse samples
        if related_subtypes and diverse_size > 0:
            diverse_pops = []
            samples_per_subtype = diverse_size // len(related_subtypes)
            
            for subtype in related_subtypes:
                pop, _ = self.generate_population(
                    seed_record,
                    population_size=samples_per_subtype,
                    target_subtype=subtype,
                    include_seed=False
                )
                diverse_pops.append(pop)
            
            diverse_pop = torch.cat(diverse_pops, dim=0)
            full_population = torch.cat([primary_pop, diverse_pop], dim=0)
        else:
            full_population = primary_pop
        
        metadata = {
            'primary_subtype': primary_subtype,
            'related_subtypes': related_subtypes,
            'total_size': len(full_population),
            'primary_size': primary_size,
            'diverse_size': diverse_size
        }
        
        return full_population, metadata
    
    def interpolate_between_subtypes(
        self,
        seed_record: torch.Tensor,
        subtype_a: int,
        subtype_b: int,
        num_steps: int = 10
    ) -> torch.Tensor:
        """
        Generate interpolated samples between two subtypes.
        
        Useful for exploring boundary cases between fraud subtypes.
        
        Args:
            seed_record: Seed record
            subtype_a: First subtype
            subtype_b: Second subtype
            num_steps: Number of interpolation steps
        
        Returns:
            Interpolated population tensor
        """
        populations = []
        
        for i in range(num_steps):
            alpha = i / (num_steps - 1)
            pop, _ = self.generate_population(
                seed_record,
                population_size=1,
                include_seed=False,
                subtype_blend=(subtype_a, subtype_b, alpha)
            )
            populations.append(pop)
        
        return torch.cat(populations, dim=0)
    
    def save(self, path: Path):
        """Save both encoder and WGAN models."""
        path.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.encoder.state_dict(), path / "cpac_encoder.pt")
        self.wgan.save(str(path / "wgan_gp.pt"))
        
        logger.info(f"Population generator saved to {path}")
    
    def load(self, path: Path):
        """Load both encoder and WGAN models."""
        self.encoder.load_state_dict(
            torch.load(path / "cpac_encoder.pt", map_location=self.device)
        )
        self.wgan.load(str(path / "wgan_gp.pt"))
        
        logger.info(f"Population generator loaded from {path}")
