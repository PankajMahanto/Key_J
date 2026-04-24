"""Capsule Network Layers for keyphrase extraction.

JOURNAL IMPROVEMENTS:
  - Residual connections from input to capsule outputs
  - Multi-scale capsule projections (narrow + wide) with gated fusion
  - Layer-normalized residual connections in digit capsule layer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(tensor, dim=-1):
    """Squash activation: normalizes capsule vectors to have length < 1."""
    squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)
    unit_vector = tensor / (torch.sqrt(squared_norm) + 1e-8)
    return scale * unit_vector


class PrimaryCapsuleLayer(nn.Module):
    """Converts dense features into capsule representations.

    IMPROVEMENT: Gated multi-scale projections + residual connection.
    """

    def __init__(self, input_dim, caps_dim=16, num_caps=32, kernel_size=1):
        super().__init__()
        self.caps_dim = caps_dim
        self.num_caps = num_caps
        self.capsule_projections = nn.ModuleList([
            nn.Linear(input_dim, caps_dim) for _ in range(num_caps)
        ])
        self.layer_norm = nn.LayerNorm(caps_dim)

        # Residual projection from input to capsule space
        self.residual_proj = nn.Linear(input_dim, caps_dim)

        # Wide projections for multi-scale features
        self.wide_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, caps_dim * 2),
                nn.GELU(),
                nn.Linear(caps_dim * 2, caps_dim),
            ) for _ in range(num_caps)
        ])

        # Gated fusion of narrow and wide projections
        self.gate = nn.Sequential(
            nn.Linear(caps_dim * 2, caps_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        residual = self.residual_proj(x)

        caps_list = []
        for i in range(self.num_caps):
            narrow = self.capsule_projections[i](x)
            wide = self.wide_projections[i](x)
            combined = torch.cat([narrow, wide], dim=-1)
            g = self.gate(combined)
            fused = g * narrow + (1 - g) * wide
            fused = fused + residual
            caps_list.append(fused)

        capsules = torch.stack(caps_list, dim=2)
        capsules = self.layer_norm(capsules)
        capsules = squash(capsules, dim=-1)
        return capsules


class DigitCapsuleLayer(nn.Module):
    """Higher-level capsule layer with standard dynamic routing.

    IMPROVEMENT: Residual skip connection from averaged primary capsules.
    """

    def __init__(self, in_caps_num, in_caps_dim, out_caps_num=2,
                 out_caps_dim=32, routing_iterations=3):
        super().__init__()
        self.in_caps_num = in_caps_num
        self.in_caps_dim = in_caps_dim
        self.out_caps_num = out_caps_num
        self.out_caps_dim = out_caps_dim
        self.routing_iterations = routing_iterations
        self.W = nn.Parameter(
            torch.randn(1, 1, in_caps_num, out_caps_num, in_caps_dim, out_caps_dim) * 0.01
        )
        self.residual_proj = nn.Linear(in_caps_dim, out_caps_dim)
        self.output_norm = nn.LayerNorm(out_caps_dim)

    def forward(self, u, routing_override=None):
        batch_size, seq_len, _, _ = u.shape
        u_expanded = u.unsqueeze(3).unsqueeze(5)
        W = self.W.expand(batch_size, seq_len, -1, -1, -1, -1)
        u_hat = torch.matmul(W, u_expanded).squeeze(-1)

        b = torch.zeros(batch_size, seq_len, self.in_caps_num, self.out_caps_num,
                        device=u.device)
        if routing_override is not None:
            b = b + routing_override

        for iteration in range(self.routing_iterations):
            c = F.softmax(b, dim=3)
            c_expanded = c.unsqueeze(-1)
            s = (c_expanded * u_hat).sum(dim=2)
            v = squash(s, dim=-1)
            if iteration < self.routing_iterations - 1:
                v_expanded = v.unsqueeze(2)
                agreement = (u_hat * v_expanded).sum(dim=-1)
                b = b + agreement

        # Residual connection from averaged input capsules
        u_mean = u.mean(dim=2)
        residual = self.residual_proj(u_mean).unsqueeze(2).expand_as(v)
        v = self.output_norm(v + 0.1 * residual)

        return v, c
