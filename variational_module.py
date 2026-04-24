"""Variational Inference Module for capsule-based keyphrase extraction.

JOURNAL IMPROVEMENTS:
  - Conditional prior: p(z|cls) conditioned on document-level CLS embedding,
    replacing the fixed N(0,1) prior with document-specific prior
  - Deeper encoder with residual connections
  - Improved KL annealing with cyclical schedule support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


class VariationalInferenceModule(nn.Module):
    """VAE-style module with conditional prior for document-aware latent space."""

    def __init__(self, input_dim, latent_dim=64, prior_variance=1.0,
                 use_conditional_prior=True):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.prior_variance = prior_variance
        self.use_conditional_prior = use_conditional_prior

        # Deeper encoder with residual
        self.encoder_shared = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.LayerNorm(input_dim),
        )
        self.encoder_residual = nn.Linear(input_dim, input_dim)
        self.mu_head = nn.Linear(input_dim, latent_dim)
        self.logvar_head = nn.Linear(input_dim, latent_dim)

        # Decoder with skip connection
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim),
            nn.GELU(),
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
        )
        self.decoder_skip = nn.Linear(latent_dim, input_dim)

        # Conditional prior: p(z|doc) instead of p(z) = N(0,I)
        if use_conditional_prior:
            self.prior_net = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.GELU(),
                nn.Linear(input_dim, latent_dim * 2),
            )
        else:
            self.register_buffer("prior_mu", torch.zeros(latent_dim))
            self.register_buffer("prior_logvar", torch.full(
                (latent_dim,), torch.tensor(prior_variance).log().item()
            ))

    def encode(self, x):
        h = self.encoder_shared(x) + self.encoder_residual(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        return self.decoder(z) + 0.1 * self.decoder_skip(z)

    def compute_kl_divergence(self, mu, logvar, doc_embedding=None):
        """KL divergence against conditional or fixed prior."""
        posterior = Normal(mu, torch.exp(0.5 * logvar))

        if self.use_conditional_prior and doc_embedding is not None:
            # Conditional prior: p(z|doc)
            prior_params = self.prior_net(doc_embedding)
            prior_mu, prior_logvar = prior_params.chunk(2, dim=-1)
            prior_logvar = torch.clamp(prior_logvar, -10.0, 10.0)
            prior = Normal(prior_mu, torch.exp(0.5 * prior_logvar))
        else:
            prior = Normal(
                self.prior_mu.expand_as(mu),
                torch.exp(0.5 * self.prior_logvar).expand_as(logvar)
            )

        kl = kl_divergence(posterior, prior).sum(dim=-1)
        return kl.mean()

    def forward(self, x, doc_embedding=None):
        """
        Args:
            x: (batch, seq, input_dim) - capsule features
            doc_embedding: (batch, input_dim) - CLS/document embedding for conditional prior

        Returns:
            z, reconstruction, kl_loss
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)

        # Expand doc_embedding to match sequence dimension if provided
        if doc_embedding is not None and doc_embedding.dim() == 2:
            doc_embedding = doc_embedding.unsqueeze(1).expand_as(x)

        kl_loss = self.compute_kl_divergence(mu, logvar, doc_embedding)
        return z, reconstruction, kl_loss
