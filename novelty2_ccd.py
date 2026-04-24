"""
=============================================================================
NOVELTY 2: Contrastive Capsule Disentanglement (CCD)
=============================================================================

JOURNAL IMPROVEMENTS:
  - Efficient InfoNCE loss (vectorized, no Python loops)
  - Hard negative mining: focus on hardest negatives for stronger gradients
  - Momentum-updated projector for more stable contrastive targets
  - Cross-capsule consistency regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


class CapsuleProjector(nn.Module):
    """Projects capsule vectors into a disentangled contrastive space."""

    def __init__(self, caps_dim, projection_dim=128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(caps_dim, caps_dim),
            nn.GELU(),
            nn.Linear(caps_dim, projection_dim),
        )
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, capsules):
        projected = self.projector(capsules)
        projected = self.layer_norm(projected)
        projected = F.normalize(projected, dim=-1)
        return projected


class CapsuleMask(nn.Module):
    """Learns a selective mask that gates capsule dimensions.

    IMPROVEMENT: Added residual + layer norm for gradient flow.
    """

    def __init__(self, caps_dim, projection_dim):
        super().__init__()
        self.mask_net = nn.Sequential(
            nn.Linear(projection_dim * 2, caps_dim),
            nn.GELU(),
            nn.Linear(caps_dim, caps_dim),
            nn.Sigmoid(),
        )
        self.layer_norm = nn.LayerNorm(caps_dim)

    def forward(self, keyphrase_proj, context_proj, capsules):
        combined = torch.cat([keyphrase_proj, context_proj], dim=-1)
        mask = self.mask_net(combined)
        masked = capsules * mask
        return self.layer_norm(masked + capsules * 0.1)  # small residual of original


class ContrastiveCapsuleDisentanglement(nn.Module):
    """NOVELTY 2: Complete CCD module.

    IMPROVEMENTS:
      - Efficient vectorized InfoNCE (no Python for-loops)
      - Hard negative mining: top-k hardest negatives per anchor
      - Momentum projector for stable queue embeddings
      - Cross-capsule consistency regularization
    """

    def __init__(self, caps_dim, out_caps_num=2, projection_dim=128,
                 temperature=0.07, queue_size=4096, hard_neg_k=64,
                 momentum=0.999):
        super().__init__()
        self.caps_dim = caps_dim
        self.out_caps_num = out_caps_num
        self.projection_dim = projection_dim
        self.temperature = temperature
        self.queue_size = queue_size
        self.hard_neg_k = hard_neg_k
        self.momentum = momentum

        self.keyphrase_projector = CapsuleProjector(caps_dim, projection_dim)
        self.context_projector = CapsuleProjector(caps_dim, projection_dim)
        self.capsule_mask = CapsuleMask(caps_dim, projection_dim)

        # Momentum projector for stable queue representations
        self.keyphrase_projector_m = copy.deepcopy(self.keyphrase_projector)
        for p in self.keyphrase_projector_m.parameters():
            p.requires_grad = False

        self.type_discriminator = nn.Sequential(
            nn.Linear(projection_dim, projection_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(projection_dim // 2, 1),
        )

        # Cross-capsule consistency head
        self.consistency_proj = nn.Linear(projection_dim, projection_dim)

        self.register_buffer("keyphrase_queue",
                             F.normalize(torch.randn(queue_size, projection_dim), dim=-1))
        self.register_buffer("context_queue",
                             F.normalize(torch.randn(queue_size, projection_dim), dim=-1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        """Update momentum projector."""
        for p, p_m in zip(self.keyphrase_projector.parameters(),
                          self.keyphrase_projector_m.parameters()):
            p_m.data = self.momentum * p_m.data + (1 - self.momentum) * p.data

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keyphrase_embeds, context_embeds):
        batch_size = keyphrase_embeds.shape[0]
        ptr = int(self.queue_ptr)
        space = self.queue_size - ptr
        n = min(batch_size, space)
        self.keyphrase_queue[ptr:ptr + n] = keyphrase_embeds[:n].detach()
        self.context_queue[ptr:ptr + n] = context_embeds[:n].detach()
        self.queue_ptr[0] = (ptr + n) % self.queue_size

    def compute_contrastive_loss(self, keyphrase_proj, context_proj):
        """InfoNCE: keyphrases are positives, contexts are negatives. Vectorized."""
        N = keyphrase_proj.shape[0]
        M = context_proj.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=keyphrase_proj.device, requires_grad=True)

        # Positive: keyphrase-keyphrase similarity (excluding self)
        pos_sim = torch.matmul(keyphrase_proj, keyphrase_proj.T) / self.temperature
        diag_mask = ~torch.eye(N, dtype=torch.bool, device=keyphrase_proj.device)

        # Negative: keyphrase-context similarity (batch + queue)
        neg_batch = torch.matmul(keyphrase_proj, context_proj.T) / self.temperature
        neg_queue = torch.matmul(keyphrase_proj, self.context_queue.T) / self.temperature
        all_neg = torch.cat([neg_batch, neg_queue], dim=-1)

        k = min(self.hard_neg_k, all_neg.shape[-1])
        hard_neg, _ = torch.topk(all_neg, k, dim=-1)

        # Vectorized InfoNCE: for each anchor, average over positives
        neg_lse = torch.logsumexp(hard_neg, dim=-1)  # (N,)
        pos_masked = pos_sim.masked_fill(~diag_mask, -1e9)
        pos_mean = (pos_sim * diag_mask.float()).sum(dim=-1) / diag_mask.float().sum(dim=-1).clamp(min=1)
        loss = (-pos_mean + neg_lse).mean()

        return loss

    def compute_disentanglement_loss(self, keyphrase_proj, context_proj):
        kp_scores = self.type_discriminator(keyphrase_proj)
        kp_labels = torch.ones_like(kp_scores)
        ctx_scores = self.type_discriminator(context_proj)
        ctx_labels = torch.zeros_like(ctx_scores)
        scores = torch.cat([kp_scores, ctx_scores], dim=0)
        labels = torch.cat([kp_labels, ctx_labels], dim=0)
        return F.binary_cross_entropy_with_logits(scores, labels)

    def compute_consistency_loss(self, kp_proj, ctx_proj):
        """Cross-capsule consistency: keyphrase projections from the same doc
        should be consistent when mapped through consistency head."""
        kp_mapped = self.consistency_proj(kp_proj)
        kp_mapped = F.normalize(kp_mapped, dim=-1)
        consistency = (kp_mapped * kp_proj).sum(dim=-1).mean()
        return 1.0 - consistency

    def forward(self, digit_capsules, labels=None):
        batch, seq, out_caps, caps_dim = digit_capsules.shape
        kp_caps = digit_capsules[:, :, 0, :]
        ctx_caps = digit_capsules[:, :, 1, :]

        kp_proj = self.keyphrase_projector(kp_caps)
        ctx_proj = self.context_projector(ctx_caps)

        enhanced_kp = self.capsule_mask(kp_proj, ctx_proj, kp_caps)
        enhanced_ctx = self.capsule_mask(ctx_proj, kp_proj, ctx_caps)
        enhanced_capsules = torch.stack([enhanced_kp, enhanced_ctx], dim=2)

        ccd_loss = torch.tensor(0.0, device=digit_capsules.device, requires_grad=True)

        if self.training and labels is not None:
            self._momentum_update()

            kp_proj_flat = kp_proj.reshape(-1, self.projection_dim)
            ctx_proj_flat = ctx_proj.reshape(-1, self.projection_dim)
            labels_flat = labels.reshape(-1)

            kp_mask = labels_flat == 1
            ctx_mask = labels_flat == 0

            if kp_mask.sum() > 1 and ctx_mask.sum() > 0:
                kp_selected = kp_proj_flat[kp_mask]
                ctx_selected = ctx_proj_flat[ctx_mask]
                contrastive_loss = self.compute_contrastive_loss(kp_selected, ctx_selected)
                disentangle_loss = self.compute_disentanglement_loss(kp_selected, ctx_selected)
                consistency_loss = self.compute_consistency_loss(kp_selected, ctx_selected)
                ccd_loss = contrastive_loss + 0.5 * disentangle_loss + 0.2 * consistency_loss
                self._dequeue_and_enqueue(kp_selected, ctx_selected)

        return enhanced_capsules, ccd_loss
