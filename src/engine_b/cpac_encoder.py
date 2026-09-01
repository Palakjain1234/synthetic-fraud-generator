"""
CPAC-Extended Autoencoder for subtype-aware latent space learning.

Based on "Fraud is Not Just Rarity: A Causal Prototype Attention Approach" (2025).
Creates well-separated, subtype-aware clusters in latent space.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


class MultiPrototypeAttentionModule(nn.Module):
    """
    Multi-prototype attention module for learning fraud subtype representations.
    
    Each prototype represents a fraud subtype (or non-fraud), and attention
    weights determine how much each sample belongs to each prototype.
    """
    
    def __init__(
        self,
        latent_dim: int,
        num_prototypes: int,
        attention_heads: int = 4
    ):
        """
        Initialize multi-prototype attention module.
        
        Args:
            latent_dim: Dimension of latent space
            num_prototypes: Number of prototypes (fraud subtypes + non-fraud)
            attention_heads: Number of attention heads
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.num_prototypes = num_prototypes
        self.attention_heads = attention_heads
        
        # Learnable prototype embeddings
        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, latent_dim)
        )
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=attention_heads,
            batch_first=True
        )
        
        # Projection layers
        self.query_proj = nn.Linear(latent_dim, latent_dim)
        self.key_proj = nn.Linear(latent_dim, latent_dim)
        self.value_proj = nn.Linear(latent_dim, latent_dim)
        
    def forward(
        self,
        latent: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention weights between latents and prototypes.
        
        Args:
            latent: Latent representations (batch_size, latent_dim)
        
        Returns:
            Tuple of (attended_latent, attention_weights)
        """
        batch_size = latent.size(0)
        
        # Expand prototypes for batch
        prototypes_expanded = self.prototypes.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # (batch_size, num_prototypes, latent_dim)
        
        # Project latent to query
        query = self.query_proj(latent).unsqueeze(1)  # (batch_size, 1, latent_dim)
        
        # Prototypes as keys and values
        key = self.key_proj(prototypes_expanded)
        value = self.value_proj(prototypes_expanded)
        
        # Compute attention
        attended, attention_weights = self.attention(
            query, key, value
        )
        
        attended = attended.squeeze(1)  # (batch_size, latent_dim)
        attention_weights = attention_weights.squeeze(1)  # (batch_size, num_prototypes)
        
        return attended, attention_weights


class CPACEncoder(nn.Module):
    """
    CPAC-Extended Autoencoder with prototype-based clustering.
    
    Combines:
    1. Autoencoder for learning latent representations
    2. Multi-prototype attention for subtype-aware clustering
    3. Adversarial training for robustness
    4. Classification head for subtype prediction
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        hidden_dims: List[int] = [256, 128],
        num_prototypes: int = 6,
        attention_heads: int = 4,
        dropout: float = 0.2
    ):
        """
        Initialize CPAC encoder.
        
        Args:
            input_dim: Input feature dimension
            latent_dim: Latent space dimension
            hidden_dims: Hidden layer dimensions
            num_prototypes: Number of prototypes (subtypes + non-fraud)
            attention_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_prototypes = num_prototypes
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        # Multi-prototype attention module
        self.prototype_attention = MultiPrototypeAttentionModule(
            latent_dim, num_prototypes, attention_heads
        )
        
        # Classification head for subtype prediction
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, num_prototypes)
        )
        
        logger.info(
            f"Initialized CPAC Encoder: input_dim={input_dim}, "
            f"latent_dim={latent_dim}, num_prototypes={num_prototypes}"
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent space."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to input space."""
        return self.decoder(z)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through CPAC encoder.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Tuple of (reconstruction, latent, attention_weights, subtype_logits)
        """
        # Encode to latent space
        latent = self.encode(x)
        
        # Apply prototype attention
        attended_latent, attention_weights = self.prototype_attention(latent)
        
        # Reconstruct from attended latent
        reconstruction = self.decode(attended_latent)
        
        # Classify subtype
        subtype_logits = self.classifier(latent)
        
        return reconstruction, latent, attention_weights, subtype_logits
    
    def get_subtype_assignment(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get subtype assignment for input samples.
        
        Args:
            x: Input features
        
        Returns:
            Tuple of (subtype_indices, confidence_scores)
        """
        with torch.no_grad():
            _, _, attention_weights, _ = self.forward(x)
            subtype_indices = torch.argmax(attention_weights, dim=1)
            confidence_scores = torch.max(attention_weights, dim=1)[0]
        
        return subtype_indices, confidence_scores


class CPACLoss(nn.Module):
    """
    Combined loss function for CPAC training.
    
    Combines:
    1. Reconstruction loss (MSE)
    2. Prototype separation loss
    3. Classification loss (if labels available)
    """
    
    def __init__(
        self,
        beta_reconstruction: float = 1.0,
        beta_prototype: float = 0.5,
        beta_classification: float = 1.0
    ):
        """
        Initialize CPAC loss.
        
        Args:
            beta_reconstruction: Weight for reconstruction loss
            beta_prototype: Weight for prototype separation loss
            beta_classification: Weight for classification loss
        """
        super().__init__()
        
        self.beta_reconstruction = beta_reconstruction
        self.beta_prototype = beta_prototype
        self.beta_classification = beta_classification
    
    def forward(
        self,
        x: torch.Tensor,
        reconstruction: torch.Tensor,
        attention_weights: torch.Tensor,
        subtype_logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.
        
        Args:
            x: Original input
            reconstruction: Reconstructed input
            attention_weights: Attention weights over prototypes
            subtype_logits: Subtype classification logits
            labels: Ground truth subtype labels (optional)
        
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Reconstruction loss
        recon_loss = F.mse_loss(reconstruction, x)
        
        # Prototype separation loss (encourage distinct clusters)
        # Maximize entropy of attention (diverse assignments)
        attention_entropy = -(attention_weights * torch.log(attention_weights + 1e-10)).sum(dim=1).mean()
        prototype_loss = -attention_entropy  # Minimize negative entropy
        
        # Classification loss (if labels provided)
        if labels is not None:
            class_loss = F.cross_entropy(subtype_logits, labels)
        else:
            class_loss = torch.tensor(0.0, device=x.device)
        
        # Combined loss
        total_loss = (
            self.beta_reconstruction * recon_loss +
            self.beta_prototype * prototype_loss +
            self.beta_classification * class_loss
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'reconstruction': recon_loss.item(),
            'prototype': prototype_loss.item(),
            'classification': class_loss.item()
        }
        
        return total_loss, loss_dict
