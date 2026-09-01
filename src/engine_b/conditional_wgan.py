"""
Conditional Wasserstein GAN with Gradient Penalty (WGAN-GP).

Generates synthetic fraud records in latent space, conditioned on fraud subtype.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


class Generator(nn.Module):
    """
    Conditional generator for WGAN-GP.
    
    Takes noise + subtype condition and generates latent representations.
    """
    
    def __init__(
        self,
        noise_dim: int,
        latent_dim: int,
        num_subtypes: int,
        hidden_dims: List[int] = [256, 512, 256]
    ):
        """
        Initialize generator.
        
        Args:
            noise_dim: Dimension of input noise vector
            latent_dim: Dimension of output latent space
            num_subtypes: Number of fraud subtypes (for conditioning)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.noise_dim = noise_dim
        self.latent_dim = latent_dim
        self.num_subtypes = num_subtypes
        
        # Condition embedding
        self.condition_embedding = nn.Embedding(num_subtypes, noise_dim)
        
        # Generator network
        layers = []
        prev_dim = noise_dim * 2  # Concatenate noise + condition
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, latent_dim))
        layers.append(nn.Tanh())  # Bound output to [-1, 1]
        
        self.network = nn.Sequential(*layers)
        
        logger.info(f"Initialized Generator: noise_dim={noise_dim}, latent_dim={latent_dim}")
    
    def forward(
        self,
        noise: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate latent representations.
        
        Args:
            noise: Random noise (batch_size, noise_dim)
            condition: Subtype condition indices (batch_size,)
        
        Returns:
            Generated latent representations (batch_size, latent_dim)
        """
        # Embed condition
        condition_embed = self.condition_embedding(condition)
        
        # Concatenate noise and condition
        x = torch.cat([noise, condition_embed], dim=1)
        
        # Generate
        latent = self.network(x)
        
        return latent


class Critic(nn.Module):
    """
    Conditional critic (discriminator) for WGAN-GP.
    
    Evaluates realness of latent representations given subtype condition.
    """
    
    def __init__(
        self,
        latent_dim: int,
        num_subtypes: int,
        hidden_dims: List[int] = [256, 512, 256]
    ):
        """
        Initialize critic.
        
        Args:
            latent_dim: Dimension of latent space
            num_subtypes: Number of fraud subtypes
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.num_subtypes = num_subtypes
        
        # Condition embedding
        self.condition_embedding = nn.Embedding(num_subtypes, latent_dim)
        
        # Critic network
        layers = []
        prev_dim = latent_dim * 2  # Concatenate latent + condition
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(0.2),
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))  # Output single score
        
        self.network = nn.Sequential(*layers)
        
        logger.info(f"Initialized Critic: latent_dim={latent_dim}")
    
    def forward(
        self,
        latent: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Evaluate latent representations.
        
        Args:
            latent: Latent representations (batch_size, latent_dim)
            condition: Subtype condition indices (batch_size,)
        
        Returns:
            Critic scores (batch_size, 1)
        """
        # Embed condition
        condition_embed = self.condition_embedding(condition)
        
        # Concatenate latent and condition
        x = torch.cat([latent, condition_embed], dim=1)
        
        # Evaluate
        score = self.network(x)
        
        return score


class ConditionalWGAN_GP:
    """
    Conditional Wasserstein GAN with Gradient Penalty.
    
    Trains a generator to produce realistic fraud latent representations
    conditioned on fraud subtype.
    """
    
    def __init__(
        self,
        noise_dim: int,
        latent_dim: int,
        num_subtypes: int,
        generator_hidden: List[int] = [256, 512, 256],
        critic_hidden: List[int] = [256, 512, 256],
        lr_g: float = 1e-4,
        lr_c: float = 1e-4,
        lambda_gp: float = 10.0,
        critic_iterations: int = 5,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize Conditional WGAN-GP.
        
        Args:
            noise_dim: Noise vector dimension
            latent_dim: Latent space dimension
            num_subtypes: Number of fraud subtypes
            generator_hidden: Generator hidden dimensions
            critic_hidden: Critic hidden dimensions
            lr_g: Generator learning rate
            lr_c: Critic learning rate
            lambda_gp: Gradient penalty coefficient
            critic_iterations: Critic updates per generator update
            device: Device to use
        """
        self.noise_dim = noise_dim
        self.latent_dim = latent_dim
        self.num_subtypes = num_subtypes
        self.lambda_gp = lambda_gp
        self.critic_iterations = critic_iterations
        self.device = device
        
        # Initialize networks
        self.generator = Generator(
            noise_dim, latent_dim, num_subtypes, generator_hidden
        ).to(device)
        
        self.critic = Critic(
            latent_dim, num_subtypes, critic_hidden
        ).to(device)
        
        # Optimizers
        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(), lr=lr_g, betas=(0.5, 0.999)
        )
        self.optimizer_c = torch.optim.Adam(
            self.critic.parameters(), lr=lr_c, betas=(0.5, 0.999)
        )
        
        logger.info(f"Initialized Conditional WGAN-GP on device: {device}")
    
    def compute_gradient_penalty(
        self,
        real_latent: torch.Tensor,
        fake_latent: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gradient penalty for WGAN-GP.
        
        Args:
            real_latent: Real latent samples
            fake_latent: Generated latent samples
            condition: Subtype conditions
        
        Returns:
            Gradient penalty loss
        """
        batch_size = real_latent.size(0)
        
        # Random weight for interpolation
        alpha = torch.rand(batch_size, 1, device=self.device)
        
        # Interpolate between real and fake
        interpolated = (
            alpha * real_latent + (1 - alpha) * fake_latent
        ).requires_grad_(True)
        
        # Critic scores for interpolated samples
        critic_interpolated = self.critic(interpolated, condition)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=critic_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(critic_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Gradient penalty
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        
        return gradient_penalty
    
    def train_step(
        self,
        real_latent: torch.Tensor,
        condition: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Single training step.
        
        Args:
            real_latent: Real latent representations (batch_size, latent_dim)
            condition: Subtype conditions (batch_size,)
        
        Returns:
            Tuple of (critic_loss, generator_loss)
        """
        batch_size = real_latent.size(0)
        
        # Train Critic
        for _ in range(self.critic_iterations):
            self.optimizer_c.zero_grad()
            
            # Real samples
            critic_real = self.critic(real_latent, condition)
            
            # Fake samples
            noise = torch.randn(batch_size, self.noise_dim, device=self.device)
            fake_latent = self.generator(noise, condition)
            critic_fake = self.critic(fake_latent.detach(), condition)
            
            # Gradient penalty
            gp = self.compute_gradient_penalty(real_latent, fake_latent, condition)
            
            # Critic loss (Wasserstein distance + GP)
            critic_loss = -(critic_real.mean() - critic_fake.mean()) + self.lambda_gp * gp
            
            critic_loss.backward()
            self.optimizer_c.step()
        
        # Train Generator
        self.optimizer_g.zero_grad()
        
        noise = torch.randn(batch_size, self.noise_dim, device=self.device)
        fake_latent = self.generator(noise, condition)
        critic_fake = self.critic(fake_latent, condition)
        
        # Generator loss (maximize critic score for fake samples)
        generator_loss = -critic_fake.mean()
        
        generator_loss.backward()
        self.optimizer_g.step()
        
        return critic_loss.item(), generator_loss.item()
    
    def generate(
        self,
        condition: torch.Tensor,
        num_samples: int
    ) -> torch.Tensor:
        """
        Generate synthetic latent representations.
        
        Args:
            condition: Subtype condition (can be single value or batch)
            num_samples: Number of samples to generate
        
        Returns:
            Generated latent representations
        """
        self.generator.eval()
        
        with torch.no_grad():
            # Prepare conditions
            if condition.dim() == 0:  # Single condition
                condition = condition.unsqueeze(0).expand(num_samples)
            
            # Generate noise
            noise = torch.randn(num_samples, self.noise_dim, device=self.device)
            
            # Generate latent
            fake_latent = self.generator(noise, condition)
        
        self.generator.train()
        
        return fake_latent
    
    def save(self, path: str):
        """Save model checkpoints."""
        torch.save({
            'generator': self.generator.state_dict(),
            'critic': self.critic.state_dict(),
            'optimizer_g': self.optimizer_g.state_dict(),
            'optimizer_c': self.optimizer_c.state_dict(),
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model checkpoints."""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g'])
        self.optimizer_c.load_state_dict(checkpoint['optimizer_c'])
        logger.info(f"Model loaded from {path}")
