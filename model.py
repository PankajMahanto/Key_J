"""
=============================================================================
E-NeuKey: Full Keyphrase Extraction Model (Journal Version)
=============================================================================

JOURNAL IMPROVEMENTS over conference version:
  1. Enhanced Feature Fusion: stat_dim 2→6 (TF-IDF, PMI, position, frequency
     variance, first occurrence, sentence centrality)
  2. Span-aware keyphrase scoring with BIO tag prediction
  3. Multi-scale capsule aggregation (token + phrase level)
  4. Conditional variational inference (document-conditioned prior)
  5. All novelty module improvements (VADR/CCD/IACP)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_encoder import TransformerEncoder
from capsule_layer import PrimaryCapsuleLayer, DigitCapsuleLayer
from variational_module import VariationalInferenceModule
from novelty1_vadr import VariationalAttentionGuidedRouting
from novelty2_ccd import ContrastiveCapsuleDisentanglement
from novelty3_iacp import InfoTheoreticAdaptivePruning


class EnhancedStatisticalFeatureFusion(nn.Module):
    """Fuses transformer embeddings with enriched statistical features.

    IMPROVEMENT: Expanded from 2 to 6 statistical features:
      [TF-IDF, PMI, position_norm, first_occur, freq_variance, sentence_centrality]
    Uses a two-layer MLP with residual for better fusion.
    """

    def __init__(self, embed_dim, stat_dim=6, hidden_dim=768):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + stat_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        # Residual from original embeddings
        self.residual_gate = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, embeddings, stat_features):
        combined = torch.cat([embeddings, stat_features], dim=-1)
        fused = self.fusion(combined)

        # Gated residual from original embeddings
        gate_input = torch.cat([fused, embeddings], dim=-1)
        gate = self.residual_gate(gate_input)
        output = gate * fused + (1 - gate) * embeddings

        return output


class SpanAwareKeyphraseScorer(nn.Module):
    """Scores tokens and spans for keyphrase relevance.

    IMPROVEMENT: Adds BIO tag prediction for multi-word keyphrase detection,
    complementing token-level binary classification with span boundaries.
    """

    def __init__(self, caps_dim, latent_dim, hidden_dim=256):
        super().__init__()
        # Binary classification: keyphrase vs context
        self.score_net = nn.Sequential(
            nn.Linear(caps_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

        # BIO tag prediction for span detection (B=begin, I=inside, O=outside)
        self.bio_head = nn.Sequential(
            nn.Linear(caps_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),  # B, I, O
        )

        # Importance scoring (Eq. 7-8)
        self.importance_proj = nn.Linear(latent_dim, caps_dim)

        # Context-aware refinement: use neighboring tokens
        self.context_conv = nn.Conv1d(
            caps_dim + latent_dim, caps_dim + latent_dim,
            kernel_size=3, padding=1, groups=1
        )

    def forward(self, capsule_features, latent_z):
        combined = torch.cat([capsule_features, latent_z], dim=-1)

        # Context-aware refinement via 1D convolution
        conv_input = combined.transpose(1, 2)  # (batch, dim, seq)
        context = self.context_conv(conv_input).transpose(1, 2)
        combined = combined + 0.3 * context  # residual context

        logits = self.score_net(combined)
        bio_logits = self.bio_head(combined)

        # Importance via cosine similarity
        theta = self.importance_proj(latent_z)
        theta = F.normalize(theta, dim=-1)
        caps_norm = F.normalize(capsule_features, dim=-1)
        importance = (caps_norm * theta).sum(dim=-1)

        return logits, importance, bio_logits


class ENeuKey(nn.Module):
    """Full E-NeuKey Keyphrase Extraction Model (Journal Version).

    Pipeline:
      1. Transformer Encoder (multi-layer aggregation)
      2. Enhanced Statistical Feature Fusion (6 features)
      3. Multi-scale Primary Capsules (with residual + gated fusion)
      4. VADR Routing (sparse top-k attention)
      5. CCD Disentanglement (hard negative mining + momentum)
      6. IACP Pruning (straight-through Gumbel)
      7. Conditional Variational Inference
      8. Span-Aware Keyphrase Scoring (binary + BIO)
    """

    def __init__(self, config=None):
        super().__init__()

        if config is None:
            config = {}

        self.pretrained_model = config.get("pretrained_model", "bert-base-uncased")
        self.hidden_dim = config.get("hidden_dim", 768)
        self.stat_dim = config.get("stat_dim", 6)
        self.caps_dim = config.get("caps_dim", 16)
        self.num_caps = config.get("num_caps", 32)
        self.out_caps_num = config.get("out_caps_num", 2)
        self.out_caps_dim = config.get("out_caps_dim", 32)
        self.latent_dim = config.get("latent_dim", 64)
        self.num_heads = config.get("num_heads", 4)
        self.routing_iterations = config.get("routing_iterations", 3)
        self.freeze_layers = config.get("freeze_layers", 8)
        self.dropout = config.get("dropout", 0.1)
        self.vadr_temperature = config.get("vadr_temperature", 0.5)
        self.ccd_temperature = config.get("ccd_temperature", 0.07)
        self.ccd_queue_size = config.get("ccd_queue_size", 4096)
        self.iacp_beta = config.get("iacp_beta", 0.01)
        self.iacp_min_active = config.get("iacp_min_active_ratio", 0.3)
        self.projection_dim = config.get("projection_dim", 128)
        self.num_feature_layers = config.get("num_feature_layers", 4)

        self.use_vadr = config.get("use_vadr", True)
        self.use_ccd = config.get("use_ccd", True)
        self.use_iacp = config.get("use_iacp", True)

        # 1. Transformer encoder (multi-layer)
        self.transformer = TransformerEncoder(
            pretrained_model=self.pretrained_model,
            hidden_dim=self.hidden_dim,
            freeze_layers=self.freeze_layers,
            dropout=self.dropout,
            num_feature_layers=self.num_feature_layers,
        )

        # 2. Enhanced feature fusion (6 statistical features)
        self.feature_fusion = EnhancedStatisticalFeatureFusion(
            embed_dim=self.hidden_dim,
            stat_dim=self.stat_dim,
            hidden_dim=self.hidden_dim,
        )

        # 3. Primary capsule layer (multi-scale + residual)
        self.primary_capsules = PrimaryCapsuleLayer(
            input_dim=self.hidden_dim,
            caps_dim=self.caps_dim,
            num_caps=self.num_caps,
        )

        # 4. Routing
        if self.use_vadr:
            self.routing = VariationalAttentionGuidedRouting(
                in_caps_num=self.num_caps,
                in_caps_dim=self.caps_dim,
                out_caps_num=self.out_caps_num,
                out_caps_dim=self.out_caps_dim,
                num_heads=self.num_heads,
                routing_iterations=self.routing_iterations,
                temperature=self.vadr_temperature,
            )
        else:
            self.routing = DigitCapsuleLayer(
                in_caps_num=self.num_caps,
                in_caps_dim=self.caps_dim,
                out_caps_num=self.out_caps_num,
                out_caps_dim=self.out_caps_dim,
                routing_iterations=self.routing_iterations,
            )

        # 5. CCD
        if self.use_ccd:
            self.ccd = ContrastiveCapsuleDisentanglement(
                caps_dim=self.out_caps_dim,
                out_caps_num=self.out_caps_num,
                projection_dim=self.projection_dim,
                temperature=self.ccd_temperature,
                queue_size=self.ccd_queue_size,
            )

        # 6. IACP
        if self.use_iacp:
            self.iacp = InfoTheoreticAdaptivePruning(
                caps_dim=self.out_caps_dim,
                out_caps_num=self.out_caps_num,
                beta=self.iacp_beta,
                min_active_ratio=self.iacp_min_active,
            )

        # 7. Conditional variational inference
        self.variational = VariationalInferenceModule(
            input_dim=self.out_caps_dim,
            latent_dim=self.latent_dim,
            use_conditional_prior=True,
        )

        # Document-level embedding for conditional prior
        self.doc_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.out_caps_dim),
            nn.GELU(),
        )

        # 8. Span-aware keyphrase scorer
        self.scorer = SpanAwareKeyphraseScorer(
            caps_dim=self.out_caps_dim,
            latent_dim=self.latent_dim,
        )

        self.feat_dropout = nn.Dropout(self.dropout)

    def forward(self, input_ids, attention_mask, stat_features,
                labels=None, iacp_temperature=1.0):
        batch_size, seq_len = input_ids.shape

        # Stage 1: Transformer encoding (multi-layer)
        token_embeddings, cls_embedding = self.transformer(input_ids, attention_mask)

        # Stage 2: Enhanced feature fusion
        fused = self.feature_fusion(token_embeddings, stat_features)
        fused = self.feat_dropout(fused)

        # Stage 3: Primary capsules (multi-scale + residual)
        primary_caps = self.primary_capsules(fused)

        # Stage 4: Routing
        if self.use_vadr:
            digit_caps, routing_coeffs, vadr_kl_loss = self.routing(primary_caps)
        else:
            digit_caps, routing_coeffs = self.routing(primary_caps)
            vadr_kl_loss = torch.tensor(0.0, device=input_ids.device)

        # Stage 5: CCD
        if self.use_ccd:
            digit_caps, ccd_loss = self.ccd(digit_caps, labels)
        else:
            ccd_loss = torch.tensor(0.0, device=input_ids.device)

        # Stage 6: IACP
        pruning_stats = {}
        if self.use_iacp:
            digit_caps, iacp_loss, pruning_stats = self.iacp(
                digit_caps, labels, iacp_temperature
            )
        else:
            iacp_loss = torch.tensor(0.0, device=input_ids.device)

        # Stage 7: Conditional variational inference
        kp_caps = digit_caps[:, :, 0, :]
        doc_embed = self.doc_proj(cls_embedding)  # (batch, out_caps_dim)
        z, reconstruction, vae_kl_loss = self.variational(kp_caps, doc_embed)
        recon_loss = F.mse_loss(reconstruction, kp_caps.detach())

        # Stage 8: Span-aware scoring
        logits, importance, bio_logits = self.scorer(kp_caps, z)

        # Loss computation
        loss_components = {
            "vadr_kl": vadr_kl_loss,
            "ccd": ccd_loss,
            "iacp": iacp_loss,
            "vae_kl": vae_kl_loss,
            "reconstruction": recon_loss,
        }

        if labels is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, 2),
                labels.reshape(-1),
                weight=torch.tensor([1.0, 3.0], device=input_ids.device),
                ignore_index=-1,
            )
            loss_components["classification"] = ce_loss

            bio_labels = self._labels_to_bio(labels, attention_mask)
            bio_loss = F.cross_entropy(
                bio_logits.reshape(-1, 3),
                bio_labels.reshape(-1),
                ignore_index=-1,
            )
            loss_components["bio"] = bio_loss
        else:
            loss_components["classification"] = torch.tensor(0.0, device=input_ids.device)
            loss_components["bio"] = torch.tensor(0.0, device=input_ids.device)

        # Simple total for standalone use; ENeuKeyLoss computes the full weighted total
        total_loss = (
            loss_components["classification"]
            + 0.3 * loss_components["bio"]
            + recon_loss
            + 0.1 * vae_kl_loss
            + 0.05 * vadr_kl_loss
            + 0.1 * ccd_loss
            + 0.05 * iacp_loss
        )
        loss_components["total"] = total_loss

        return {
            "logits": logits,
            "importance": importance,
            "bio_logits": bio_logits,
            "total_loss": total_loss,
            "loss_components": loss_components,
            "pruning_stats": pruning_stats,
            "routing_coeffs": routing_coeffs,
            "digit_capsules": digit_caps,
            "latent_z": z,
        }

    def _labels_to_bio(self, labels, attention_mask):
        """Convert binary labels to BIO tags: B=0, I=1, O=2. Vectorized."""
        is_kp = (labels == 1)
        prev_kp = F.pad(is_kp[:, :-1], (1, 0), value=0)
        bio = torch.full_like(labels, 2)
        bio[is_kp & ~prev_kp] = 0  # B
        bio[is_kp & prev_kp] = 1   # I
        bio[attention_mask == 0] = -1
        return bio

    def extract_keyphrases(self, input_ids, attention_mask, stat_features,
                           tokens_list, top_k=5, diversity_weight=0.3):
        """Extract keyphrases using span-aware scoring + MMR diversity."""
        self.eval()
        with torch.no_grad():
            output = self.forward(input_ids, attention_mask, stat_features)

        logits = output["logits"]
        importance = output["importance"]
        bio_logits = output["bio_logits"]

        probs = F.softmax(logits, dim=-1)[:, :, 1]
        bio_probs = F.softmax(bio_logits, dim=-1)

        bio_kp_prob = 1.0 - bio_probs[:, :, 2]
        scores = 0.5 * probs + 0.2 * bio_kp_prob + 0.3 * torch.sigmoid(importance)

        batch_keyphrases = []
        for b in range(input_ids.shape[0]):
            mask = attention_mask[b].bool()
            subword_scores = scores[b][mask].cpu().numpy()

            if b < len(tokens_list):
                subword_tokens = tokens_list[b]
            else:
                subword_tokens = [f"token_{i}" for i in range(mask.sum().item())]

            words, word_scores, word_indices = self._merge_subwords(
                subword_tokens, subword_scores
            )

            spans = self._extract_spans(word_scores, words, len(words), threshold=0.4)

            latent = output["latent_z"][b][mask].cpu()
            selected = self._mmr_select(spans, latent, top_k, diversity_weight)
            batch_keyphrases.append(selected)

        return batch_keyphrases

    @staticmethod
    def _merge_subwords(subword_tokens, subword_scores):
        """Merge BERT subword tokens into whole words with aggregated scores."""
        words = []
        word_scores = []
        word_indices = []
        special = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "<s>", "</s>", "<pad>"}

        current_word = ""
        current_scores = []
        current_indices = []

        for i, (tok, sc) in enumerate(zip(subword_tokens, subword_scores)):
            if tok in special:
                if current_word:
                    words.append(current_word)
                    word_scores.append(float(sum(current_scores) / len(current_scores)))
                    word_indices.append(current_indices[:])
                    current_word = ""
                    current_scores = []
                    current_indices = []
                continue

            if tok.startswith("##"):
                current_word += tok[2:]
                current_scores.append(sc)
                current_indices.append(i)
            else:
                if current_word:
                    words.append(current_word)
                    word_scores.append(float(sum(current_scores) / len(current_scores)))
                    word_indices.append(current_indices[:])
                current_word = tok
                current_scores = [sc]
                current_indices = [i]

        if current_word:
            words.append(current_word)
            word_scores.append(float(sum(current_scores) / len(current_scores)))
            word_indices.append(current_indices[:])

        import numpy as np
        return words, np.array(word_scores, dtype=np.float32), word_indices

    def _extract_spans(self, scores, tokens, seq_len, threshold=0.4):
        """Group consecutive high-scoring words into keyphrase spans."""
        spans = []
        current_span_tokens = []
        current_span_score = 0.0
        current_span_indices = []

        for i in range(min(len(tokens), seq_len)):
            if i >= len(scores):
                break
            if scores[i] >= threshold:
                current_span_tokens.append(tokens[i])
                current_span_score += scores[i]
                current_span_indices.append(i)
            else:
                if current_span_tokens:
                    kp_str = " ".join(current_span_tokens)
                    avg_score = current_span_score / len(current_span_tokens)
                    spans.append((kp_str, float(avg_score), current_span_indices))
                    current_span_tokens = []
                    current_span_score = 0.0
                    current_span_indices = []

        if current_span_tokens:
            kp_str = " ".join(current_span_tokens)
            avg_score = current_span_score / len(current_span_tokens)
            spans.append((kp_str, float(avg_score), current_span_indices))

        in_span = set()
        for _, _, indices in spans:
            in_span.update(indices)

        for i in range(min(len(tokens), seq_len, len(scores))):
            if i not in in_span and scores[i] >= threshold * 0.8:
                spans.append((tokens[i], float(scores[i]), [i]))

        spans.sort(key=lambda x: x[1], reverse=True)
        return spans

    def _mmr_select(self, spans, latent, top_k, diversity_weight):
        """Maximal Marginal Relevance selection for diverse keyphrases."""
        if not spans:
            return []

        selected = []
        selected_embeds = []
        remaining = list(range(len(spans)))

        for _ in range(min(top_k, len(spans))):
            best_idx = None
            best_score = -float("inf")

            for idx in remaining:
                kp_str, score, indices = spans[idx]
                relevance = score

                diversity_penalty = 0.0
                if selected_embeds:
                    valid_indices = [j for j in indices if j < latent.shape[0]]
                    if valid_indices:
                        emb = latent[valid_indices].mean(dim=0)
                        sims = [F.cosine_similarity(emb.unsqueeze(0), se.unsqueeze(0)).item()
                                for se in selected_embeds]
                        diversity_penalty = max(sims)

                mmr = relevance - diversity_weight * diversity_penalty
                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx

            if best_idx is not None:
                kp_str, score, indices = spans[best_idx]
                selected.append((kp_str, score))
                valid_indices = [j for j in indices if j < latent.shape[0]]
                if valid_indices:
                    selected_embeds.append(latent[valid_indices].mean(dim=0))
                remaining.remove(best_idx)

        return selected

    def get_config(self):
        return {
            "pretrained_model": self.pretrained_model,
            "hidden_dim": self.hidden_dim,
            "stat_dim": self.stat_dim,
            "caps_dim": self.caps_dim,
            "num_caps": self.num_caps,
            "out_caps_num": self.out_caps_num,
            "out_caps_dim": self.out_caps_dim,
            "latent_dim": self.latent_dim,
            "num_heads": self.num_heads,
            "routing_iterations": self.routing_iterations,
            "num_feature_layers": self.num_feature_layers,
            "use_vadr": self.use_vadr,
            "use_ccd": self.use_ccd,
            "use_iacp": self.use_iacp,
        }
