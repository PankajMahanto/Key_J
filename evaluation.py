"""
=============================================================================
Task 11: Evaluation Metrics for E-NeuKey
=============================================================================

Implements evaluation metrics from Section IV-D:
  - Precision, Recall, F1-score (against gold-standard keyphrases at top-k)
  - Coherence (Eq. 12): pairwise cosine similarity of top-n keyphrase embeddings
  - Diversity (Eq. 13): 1 - Coherence
  - Token-level classification metrics (accuracy, macro-F1)
"""

import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Token-level classification metrics
# --------------------------------------------------------------------------

def compute_token_metrics(predictions: np.ndarray,
                          labels: np.ndarray,
                          attention_mask: np.ndarray) -> Dict[str, float]:
    """Compute token-level classification metrics.

    Args:
        predictions: (N, seq) - predicted class per token
        labels: (N, seq) - ground truth
        attention_mask: (N, seq) - valid token mask

    Returns:
        dict with accuracy, precision, recall, f1 for keyphrase class
    """
    mask = attention_mask.astype(bool).flatten()
    preds = predictions.flatten()[mask]
    golds = labels.flatten()[mask]

    # Overall accuracy
    accuracy = (preds == golds).mean()

    # Keyphrase class (label=1) metrics
    tp = ((preds == 1) & (golds == 1)).sum()
    fp = ((preds == 1) & (golds == 0)).sum()
    fn = ((preds == 0) & (golds == 1)).sum()
    tn = ((preds == 0) & (golds == 0)).sum()

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    # Context class metrics
    ctx_precision = tn / (tn + fn + 1e-10)
    ctx_recall = tn / (tn + fp + 1e-10)
    ctx_f1 = 2 * ctx_precision * ctx_recall / (ctx_precision + ctx_recall + 1e-10)

    macro_f1 = (f1 + ctx_f1) / 2.0

    return {
        "accuracy": float(accuracy),
        "keyphrase_precision": float(precision),
        "keyphrase_recall": float(recall),
        "keyphrase_f1": float(f1),
        "context_precision": float(ctx_precision),
        "context_recall": float(ctx_recall),
        "context_f1": float(ctx_f1),
        "macro_f1": float(macro_f1),
    }


# --------------------------------------------------------------------------
# Keyphrase-level extraction metrics (Precision, Recall, F1 at top-k)
# --------------------------------------------------------------------------

def normalize_keyphrase(kp: str) -> str:
    """Normalize a keyphrase for matching."""
    return " ".join(kp.lower().strip().split())


def compute_extraction_metrics(
    predicted_keyphrases: List[List[str]],
    gold_keyphrases: List[List[str]],
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """Compute keyphrase extraction Precision, Recall, F1.

    Following Section IV-D: computed against gold-standard keyphrases,
    measured for top-k extracted phrases.

    Args:
        predicted_keyphrases: list of predicted keyphrase lists per document
        gold_keyphrases: list of gold keyphrase lists per document
        top_k: if set, only evaluate top-k predictions per document;
               if None, use the number of gold keyphrases per document

    Returns:
        dict with precision, recall, f1 (macro-averaged)
    """
    precisions = []
    recalls = []
    f1s = []

    for preds, golds in zip(predicted_keyphrases, gold_keyphrases):
        # Normalize
        gold_set = set(normalize_keyphrase(g) for g in golds if g.strip())

        if not gold_set:
            continue

        k = top_k if top_k else len(gold_set)
        pred_set = set(normalize_keyphrase(p) for p in preds[:k] if p.strip())

        if not pred_set:
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            continue

        tp = len(pred_set & gold_set)
        p = tp / len(pred_set)
        r = tp / len(gold_set)
        f = 2 * p * r / (p + r + 1e-10)

        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    if not precisions:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }


def compute_partial_match_metrics(
    predicted_keyphrases: List[List[str]],
    gold_keyphrases: List[List[str]],
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """Compute keyphrase metrics with partial (token-overlap) matching.

    Useful for multi-word keyphrases where exact match is too strict.
    """
    precisions = []
    recalls = []

    for preds, golds in zip(predicted_keyphrases, gold_keyphrases):
        gold_tokens = set()
        for g in golds:
            gold_tokens.update(g.lower().strip().split())

        if not gold_tokens:
            continue

        k = top_k if top_k else len(golds)
        pred_tokens = set()
        for p in preds[:k]:
            pred_tokens.update(p.lower().strip().split())

        if not pred_tokens:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        overlap = len(pred_tokens & gold_tokens)
        precisions.append(overlap / len(pred_tokens))
        recalls.append(overlap / len(gold_tokens))

    if not precisions:
        return {"partial_precision": 0.0, "partial_recall": 0.0, "partial_f1": 0.0}

    avg_p = float(np.mean(precisions))
    avg_r = float(np.mean(recalls))
    avg_f1 = 2 * avg_p * avg_r / (avg_p + avg_r + 1e-10)

    return {
        "partial_precision": avg_p,
        "partial_recall": avg_r,
        "partial_f1": avg_f1,
    }


# --------------------------------------------------------------------------
# Semantic quality metrics (Coherence, Diversity)
# --------------------------------------------------------------------------

def compute_coherence(
    keyphrase_embeddings: List[np.ndarray],
) -> float:
    """Compute coherence as average pairwise cosine similarity.

    Implements Eq. (12):
      Coherence(K_d) = (1 / n(n-1)) Σ_{i≠j} cos(φ(p_i), φ(p_j))

    Args:
        keyphrase_embeddings: list of embedding arrays per document,
                              each of shape (n_keyphrases, embed_dim)

    Returns:
        mean_coherence: float
    """
    coherences = []

    for embeds in keyphrase_embeddings:
        if embeds.shape[0] < 2:
            continue

        # L2 normalize
        norms = np.linalg.norm(embeds, axis=-1, keepdims=True) + 1e-10
        normalized = embeds / norms

        # Pairwise cosine similarity
        sim_matrix = normalized @ normalized.T
        n = sim_matrix.shape[0]

        # Exclude diagonal
        mask = ~np.eye(n, dtype=bool)
        pairwise = sim_matrix[mask]
        coherences.append(float(pairwise.mean()))

    if not coherences:
        return 0.0
    return float(np.mean(coherences))


def compute_diversity(keyphrase_embeddings: List[np.ndarray]) -> float:
    """Compute diversity as 1 - coherence.

    Implements Eq. (13): Diversity(K_d) = 1 - Coherence(K_d)
    """
    coherence = compute_coherence(keyphrase_embeddings)
    return 1.0 - coherence


# --------------------------------------------------------------------------
# Full evaluation pipeline
# --------------------------------------------------------------------------

class ENeuKeyEvaluator:
    """Complete evaluator for the E-NeuKey model.

    Computes all metrics in a single pass over the test set.
    """

    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @torch.no_grad()
    def evaluate(self, dataloader, top_k=5) -> Dict[str, float]:
        """Run full evaluation on a DataLoader.

        Args:
            dataloader: test DataLoader
            top_k: number of keyphrases to extract per document

        Returns:
            metrics: dict with all evaluation metrics
        """
        self.model.eval()

        all_preds = []
        all_labels = []
        all_masks = []
        all_pred_keyphrases = []
        all_gold_keyphrases = []
        all_kp_embeddings = []
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            stat_features = batch["stat_features"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Forward pass
            output = self.model(input_ids, attention_mask, stat_features, labels)

            # Token-level predictions
            logits = output["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
            all_masks.append(attention_mask.cpu().numpy())

            # Loss tracking
            total_loss += output["total_loss"].item()
            n_batches += 1

            # Keyphrase extraction with proper subword tokens
            tokens_list = []
            for b in range(input_ids.shape[0]):
                mask_b = attention_mask[b].bool()
                ids = input_ids[b][mask_b]
                tokens = self.tokenizer.convert_ids_to_tokens(ids.cpu().tolist())
                tokens_list.append(tokens)

            extracted = self.model.extract_keyphrases(
                input_ids, attention_mask, stat_features, tokens_list, top_k
            )

            for b in range(len(extracted)):
                pred_kps = [kp for kp, _ in extracted[b]]
                all_pred_keyphrases.append(pred_kps)
                all_gold_keyphrases.append(batch["keyphrases"][b])

                # Keyphrase embeddings for coherence/diversity
                kp_caps = output["digit_capsules"][b, :, 0, :]
                mask = attention_mask[b].bool()
                importance = output["importance"][b][mask]
                k = min(top_k, importance.shape[0])
                topk_idx = torch.topk(importance, k).indices
                kp_embeds = kp_caps[mask][topk_idx].cpu().numpy()
                all_kp_embeddings.append(kp_embeds)

        # Aggregate metrics
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_masks = np.concatenate(all_masks, axis=0)

        # Token-level metrics
        token_metrics = compute_token_metrics(all_preds, all_labels, all_masks)

        # Keyphrase extraction metrics
        extraction_metrics = compute_extraction_metrics(
            all_pred_keyphrases, all_gold_keyphrases, top_k
        )
        partial_metrics = compute_partial_match_metrics(
            all_pred_keyphrases, all_gold_keyphrases, top_k
        )

        # Semantic quality metrics
        coherence = compute_coherence(all_kp_embeddings)
        diversity = compute_diversity(all_kp_embeddings)

        # Combine all
        metrics = {
            "avg_loss": total_loss / max(n_batches, 1),
            **token_metrics,
            **extraction_metrics,
            **partial_metrics,
            "coherence": coherence,
            "diversity": diversity,
        }

        return metrics

    @staticmethod
    def format_metrics(metrics: Dict[str, float]) -> str:
        """Format metrics dict into a readable string."""
        lines = ["=" * 60, "E-NeuKey Evaluation Results", "=" * 60]

        sections = {
            "Token-Level Classification": [
                "accuracy", "keyphrase_precision", "keyphrase_recall",
                "keyphrase_f1", "macro_f1"
            ],
            "Keyphrase Extraction (Exact Match)": [
                "precision", "recall", "f1"
            ],
            "Keyphrase Extraction (Partial Match)": [
                "partial_precision", "partial_recall", "partial_f1"
            ],
            "Semantic Quality": [
                "coherence", "diversity"
            ],
        }

        for section_name, keys in sections.items():
            lines.append(f"\n{section_name}:")
            lines.append("-" * 40)
            for key in keys:
                if key in metrics:
                    lines.append(f"  {key:30s}: {metrics[key]:.4f}")

        if "avg_loss" in metrics:
            lines.append(f"\n  {'avg_loss':30s}: {metrics['avg_loss']:.4f}")

        lines.append("=" * 60)
        return "\n".join(lines)
