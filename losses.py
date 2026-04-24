"""
=============================================================================
Custom Loss Functions for E-NeuKey (Journal Version)
=============================================================================

JOURNAL IMPROVEMENTS:
  1. Focal Loss replacing weighted CE for better hard-example mining
  2. Uncertainty-based dynamic loss weighting (Kendall et al., 2018)
     — each loss weight is learned as a log-variance parameter
  3. BIO span loss for multi-word keyphrase boundaries
  4. Label smoothing for regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Focuses training on hard, misclassified examples by down-weighting
    well-classified ones. Much better than simple class weighting for
    the extreme imbalance in keyphrase labeling.
    """

    def __init__(self, alpha=None, gamma=2.0, ignore_index=-1, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        """
        Args:
            logits: (N, C)
            targets: (N,) class indices
        """
        valid = targets != self.ignore_index
        logits = logits[valid]
        targets = targets[valid]

        if logits.numel() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        num_classes = logits.shape[-1]

        # Label smoothing
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            smooth_targets = F.one_hot(targets, num_classes).float()

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # Focal modulation
        focal_weight = (1 - probs) ** self.gamma

        # Alpha weighting per class
        if self.alpha is not None:
            alpha_weight = self.alpha[targets].unsqueeze(-1)
            focal_weight = focal_weight * alpha_weight

        loss = -(focal_weight * smooth_targets * log_probs).sum(dim=-1)
        return loss.mean()


class ELBOLoss(nn.Module):
    """Evidence Lower Bound loss with cyclical KL annealing."""

    def __init__(self, kl_weight=1.0, kl_annealing_steps=5000):
        super().__init__()
        self.kl_weight = kl_weight
        self.kl_annealing_steps = kl_annealing_steps
        self.register_buffer("step", torch.tensor(0, dtype=torch.long))

    def get_kl_weight(self):
        if self.kl_annealing_steps <= 0:
            return self.kl_weight
        # Cyclical annealing: ramp up, then hold, repeat
        cycle_len = self.kl_annealing_steps
        position = self.step.item() % cycle_len
        ratio = min(1.0, position / (cycle_len * 0.5))
        return self.kl_weight * ratio

    def forward(self, reconstruction, target, kl_divergence):
        recon_loss = F.mse_loss(reconstruction, target)
        kl_w = self.get_kl_weight()
        weighted_kl = kl_w * kl_divergence
        elbo_loss = recon_loss + weighted_kl
        if self.training:
            self.step += 1
        return elbo_loss, {
            "recon_loss": recon_loss,
            "weighted_kl": weighted_kl,
            "kl_weight": kl_w,
        }


class RelevanceLoss(nn.Module):
    """Keyphrase relevance loss with improved margin."""

    def __init__(self, margin=0.4):
        super().__init__()
        self.margin = margin

    def forward(self, keyphrase_embeddings, document_embedding, labels, attention_mask):
        kp_norm = F.normalize(keyphrase_embeddings, dim=-1)
        doc_norm = F.normalize(document_embedding, dim=-1).unsqueeze(1)
        cos_sim = (kp_norm * doc_norm).sum(dim=-1)

        mask = attention_mask.float()
        kp_mask = (labels == 1).float() * mask
        ctx_mask = (labels == 0).float() * mask

        if kp_mask.sum() > 0:
            kp_loss = (1.0 - cos_sim) * kp_mask
            kp_loss = kp_loss.sum() / (kp_mask.sum() + 1e-10)
        else:
            kp_loss = torch.tensor(0.0, device=keyphrase_embeddings.device)

        if ctx_mask.sum() > 0:
            ctx_loss = F.relu(cos_sim - self.margin) * ctx_mask
            ctx_loss = ctx_loss.sum() / (ctx_mask.sum() + 1e-10)
        else:
            ctx_loss = torch.tensor(0.0, device=keyphrase_embeddings.device)

        return kp_loss + 0.5 * ctx_loss


class DiversityLoss(nn.Module):
    """Keyphrase diversity loss with adaptive margin."""

    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, keyphrase_embeddings, labels, attention_mask):
        batch_size = keyphrase_embeddings.shape[0]
        total_loss = torch.tensor(0.0, device=keyphrase_embeddings.device)
        count = 0

        for b in range(batch_size):
            mask = (labels[b] == 1) & (attention_mask[b] == 1)
            kp_embeds = keyphrase_embeddings[b][mask]
            if kp_embeds.shape[0] < 2:
                continue
            kp_norm = F.normalize(kp_embeds, dim=-1)
            sim_matrix = torch.matmul(kp_norm, kp_norm.T)
            n = sim_matrix.shape[0]
            mask_diag = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
            pairwise_sims = sim_matrix[mask_diag]
            diversity_penalty = F.relu(pairwise_sims - self.margin)
            total_loss = total_loss + diversity_penalty.mean()
            count += 1

        if count > 0:
            total_loss = total_loss / count
        return total_loss


class CoherenceLoss(nn.Module):
    """Keyphrase coherence loss."""

    def __init__(self, target_coherence=0.5):
        super().__init__()
        self.target_coherence = target_coherence

    def forward(self, keyphrase_embeddings, importance_scores, attention_mask):
        batch_size = keyphrase_embeddings.shape[0]
        total_loss = torch.tensor(0.0, device=keyphrase_embeddings.device)
        count = 0

        for b in range(batch_size):
            mask = attention_mask[b].bool()
            scores = importance_scores[b][mask]
            k = min(10, scores.shape[0])
            topk_indices = torch.topk(scores, k).indices
            top_embeds = keyphrase_embeddings[b][mask][topk_indices]
            if top_embeds.shape[0] < 2:
                continue
            top_norm = F.normalize(top_embeds, dim=-1)
            sim_matrix = torch.matmul(top_norm, top_norm.T)
            n = sim_matrix.shape[0]
            mask_diag = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
            coherence = sim_matrix[mask_diag].mean()
            total_loss = total_loss + (coherence - self.target_coherence) ** 2
            count += 1

        if count > 0:
            total_loss = total_loss / count
        return total_loss


class DynamicLossWeighting(nn.Module):
    """Uncertainty-based dynamic loss weighting (Kendall et al., 2018).

    Each loss weight is parameterized as a learnable log-variance:
      weighted_loss_i = (1 / (2 * sigma_i^2)) * loss_i + log(sigma_i)
    """

    def __init__(self, num_losses, initial_weights=None):
        super().__init__()
        if initial_weights is not None:
            init = -torch.log(torch.tensor(initial_weights, dtype=torch.float32))
        else:
            init = torch.zeros(num_losses)
        self.log_vars = nn.Parameter(init)

    def forward(self, losses):
        total = torch.tensor(0.0, device=losses[0].device)
        weights = []
        for i, loss in enumerate(losses):
            clamped = self.log_vars[i].clamp(-4.0, 4.0)
            precision = torch.exp(-clamped)
            total = total + precision * loss + clamped
            weights.append(precision.item())
        return total, weights


class ENeuKeyLoss(nn.Module):
    """Complete E-NeuKey loss with focal loss + dynamic weighting.

    IMPROVEMENTS:
      - Focal loss for classification (replaces weighted CE)
      - Dynamic uncertainty-based weighting with proper initialization
      - BIO span loss
      - Label smoothing
      - Novelty warmup: gradually increase novelty loss contribution
    """

    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = {}

        kp_weight = config.get("keyphrase_class_weight", 3.0)
        self.focal_loss = FocalLoss(
            alpha=[1.0, kp_weight],
            gamma=config.get("focal_gamma", 2.0),
            label_smoothing=config.get("label_smoothing", 0.05),
        )

        self.bio_loss_weight = config.get("lambda_bio", 0.3)

        self.elbo_loss = ELBOLoss(
            kl_weight=config.get("lambda_kl", 0.1),
            kl_annealing_steps=config.get("kl_annealing_steps", 5000),
        )
        self.relevance_loss = RelevanceLoss(margin=config.get("relevance_margin", 0.4))
        self.diversity_loss = DiversityLoss(margin=config.get("diversity_margin", 0.5))
        self.coherence_loss = CoherenceLoss(
            target_coherence=config.get("target_coherence", 0.5)
        )

        # Initial weights: classification losses high, novelty losses low
        # [focal, bio, recon, kl, relevance, diversity, coherence, vadr, ccd, iacp]
        initial_weights = [1.0, 0.3, 0.5, 0.1, 0.3, 0.2, 0.1, 0.05, 0.1, 0.05]
        self.dynamic_weighting = DynamicLossWeighting(10, initial_weights)

        self.lambda_entropy = config.get("lambda_entropy", 0.01)

        self.novelty_warmup_epochs = config.get("novelty_warmup_epochs", 5)
        self.register_buffer("current_epoch", torch.tensor(0, dtype=torch.long))

    def set_epoch(self, epoch):
        self.current_epoch.fill_(epoch)

    def _novelty_scale(self):
        """Warmup scale for novelty losses: ramps from 0 to 1."""
        if self.novelty_warmup_epochs <= 0:
            return 1.0
        return min(1.0, float(self.current_epoch) / self.novelty_warmup_epochs)

    def forward(self, model_output, labels, attention_mask):
        device = labels.device
        loss_dict = {}
        novelty_s = self._novelty_scale()

        logits = model_output["logits"]
        focal = self.focal_loss(logits.reshape(-1, 2), labels.reshape(-1))
        loss_dict["focal_loss"] = focal

        if "bio_logits" in model_output:
            bio_logits = model_output["bio_logits"]
            bio_labels = self._labels_to_bio(labels, attention_mask)
            bio_loss = F.cross_entropy(
                bio_logits.reshape(-1, 3), bio_labels.reshape(-1), ignore_index=-1
            )
        else:
            bio_loss = torch.tensor(0.0, device=device)
        loss_dict["bio_loss"] = bio_loss

        probs = F.softmax(logits, dim=-1).clamp(1e-8, 1.0)
        entropy = -(probs * probs.log()).sum(dim=-1)
        mask = attention_mask.float()
        entropy_loss = (entropy * mask).sum() / (mask.sum() + 1e-10)
        loss_dict["entropy_loss"] = entropy_loss

        vadr_kl = model_output["loss_components"].get(
            "vadr_kl", torch.tensor(0.0, device=device))
        ccd_loss = model_output["loss_components"].get(
            "ccd", torch.tensor(0.0, device=device))
        iacp_loss = model_output["loss_components"].get(
            "iacp", torch.tensor(0.0, device=device))
        vae_kl = model_output["loss_components"].get(
            "vae_kl", torch.tensor(0.0, device=device))
        recon_loss = model_output["loss_components"].get(
            "reconstruction", torch.tensor(0.0, device=device))

        loss_dict["vadr_kl"] = vadr_kl
        loss_dict["ccd_loss"] = ccd_loss
        loss_dict["iacp_loss"] = iacp_loss
        loss_dict["vae_kl"] = vae_kl
        loss_dict["recon_loss"] = recon_loss

        kp_caps = model_output["digit_capsules"][:, :, 0, :]
        doc_embed = kp_caps.mean(dim=1)
        rel_loss = self.relevance_loss(kp_caps, doc_embed, labels, attention_mask)
        loss_dict["relevance_loss"] = rel_loss

        div_loss = self.diversity_loss(kp_caps, labels, attention_mask)
        loss_dict["diversity_loss"] = div_loss

        coh_loss = self.coherence_loss(
            kp_caps, model_output["importance"], attention_mask
        )
        loss_dict["coherence_loss"] = coh_loss

        # Apply novelty warmup: scale down novelty losses early in training
        component_losses = [
            focal, bio_loss, recon_loss, vae_kl,
            rel_loss, div_loss, coh_loss,
            novelty_s * vadr_kl, novelty_s * ccd_loss, novelty_s * iacp_loss,
        ]

        total_loss, learned_weights = self.dynamic_weighting(component_losses)
        total_loss = total_loss + self.lambda_entropy * entropy_loss

        loss_dict["total_loss"] = total_loss
        loss_dict["learned_weights"] = learned_weights
        loss_dict["novelty_scale"] = novelty_s

        return total_loss, loss_dict

    def _labels_to_bio(self, labels, attention_mask):
        """Convert binary labels to BIO tags. Vectorized."""
        is_kp = (labels == 1)
        prev_kp = F.pad(is_kp[:, :-1], (1, 0), value=0)
        bio = torch.full_like(labels, 2)
        bio[is_kp & ~prev_kp] = 0  # B
        bio[is_kp & prev_kp] = 1   # I
        bio[attention_mask == 0] = -1
        return bio
