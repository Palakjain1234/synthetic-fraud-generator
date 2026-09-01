"""Tests for CPAC Encoder."""
import pytest
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from engine_b.cpac_encoder import CPACEncoder, MultiPrototypeAttentionModule, CPACLoss


@pytest.fixture
def sample_batch():
    """Create sample batch data."""
    batch_size = 32
    input_dim = 50
    return torch.randn(batch_size, input_dim)


def test_prototype_attention_init():
    """Test prototype attention module initialization."""
    module = MultiPrototypeAttentionModule(
        latent_dim=64,
        num_prototypes=6,
        attention_heads=4
    )
    
    assert module.latent_dim == 64
    assert module.num_prototypes == 6
    assert module.prototypes.shape == (6, 64)


def test_prototype_attention_forward():
    """Test prototype attention forward pass."""
    module = MultiPrototypeAttentionModule(
        latent_dim=64,
        num_prototypes=6,
        attention_heads=4
    )
    
    latent = torch.randn(32, 64)
    attended, attention_weights = module(latent)
    
    assert attended.shape == (32, 64)
    assert attention_weights.shape == (32, 6)
    # Attention weights should sum to ~1
    assert torch.allclose(attention_weights.sum(dim=1), torch.ones(32), atol=1e-5)


def test_cpac_encoder_init():
    """Test CPAC encoder initialization."""
    encoder = CPACEncoder(
        input_dim=50,
        latent_dim=64,
        hidden_dims=[256, 128],
        num_prototypes=6,
        attention_heads=4
    )
    
    assert encoder.input_dim == 50
    assert encoder.latent_dim == 64
    assert encoder.num_prototypes == 6


def test_cpac_encoder_forward(sample_batch):
    """Test CPAC encoder forward pass."""
    encoder = CPACEncoder(
        input_dim=50,
        latent_dim=64,
        num_prototypes=6
    )
    
    recon, latent, attention, logits = encoder(sample_batch)
    
    assert recon.shape == sample_batch.shape
    assert latent.shape == (32, 64)
    assert attention.shape == (32, 6)
    assert logits.shape == (32, 6)


def test_cpac_encoder_encode_decode(sample_batch):
    """Test encode and decode separately."""
    encoder = CPACEncoder(input_dim=50, latent_dim=64, num_prototypes=6)
    
    latent = encoder.encode(sample_batch)
    assert latent.shape == (32, 64)
    
    decoded = encoder.decode(latent)
    assert decoded.shape == sample_batch.shape


def test_cpac_encoder_subtype_assignment(sample_batch):
    """Test subtype assignment."""
    encoder = CPACEncoder(input_dim=50, latent_dim=64, num_prototypes=6)
    
    subtype_indices, confidence = encoder.get_subtype_assignment(sample_batch)
    
    assert subtype_indices.shape == (32,)
    assert confidence.shape == (32,)
    assert all(subtype_indices >= 0)
    assert all(subtype_indices < 6)
    assert all(confidence >= 0) and all(confidence <= 1)


def test_cpac_loss():
    """Test CPAC loss computation."""
    loss_fn = CPACLoss(
        beta_reconstruction=1.0,
        beta_prototype=0.5,
        beta_classification=1.0
    )
    
    batch_size = 32
    input_dim = 50
    
    x = torch.randn(batch_size, input_dim)
    reconstruction = torch.randn(batch_size, input_dim)
    attention_weights = torch.softmax(torch.randn(batch_size, 6), dim=1)
    subtype_logits = torch.randn(batch_size, 6)
    labels = torch.randint(0, 6, (batch_size,))
    
    total_loss, loss_dict = loss_fn(
        x, reconstruction, attention_weights, subtype_logits, labels
    )
    
    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.numel() == 1
    assert 'total' in loss_dict
    assert 'reconstruction' in loss_dict
    assert 'prototype' in loss_dict
    assert 'classification' in loss_dict
