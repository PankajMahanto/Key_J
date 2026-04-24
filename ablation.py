"""
=============================================================================
Task 13: Novelty Ablation Experiment Script
=============================================================================

Runs the full model and ablation variants to demonstrate each novelty's
individual contribution:
  1. Full model (VADR + CCD + IACP)
  2. No VADR (standard routing, CCD + IACP)
  3. No CCD (VADR + IACP, no contrastive disentanglement)
  4. No IACP (VADR + CCD, no adaptive pruning)
  5. Base only (no novelties — standard capsule + VAE)

Generates ablation tables, per-component loss curves, and significance tests.
"""

import os
import json
import logging
import time
from itertools import product
from typing import Dict, List, Optional

import torch
import numpy as np

from model import ENeuKey
from losses import ENeuKeyLoss
from training import Trainer
from evaluation import ENeuKeyEvaluator

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Ablation configurations
# --------------------------------------------------------------------------

ABLATION_CONFIGS = {
    "full": {
        "name": "Full Model (VADR + CCD + IACP)",
        "use_vadr": True,
        "use_ccd": True,
        "use_iacp": True,
    },
    "no_vadr": {
        "name": "w/o VADR (Standard Routing)",
        "use_vadr": False,
        "use_ccd": True,
        "use_iacp": True,
    },
    "no_ccd": {
        "name": "w/o CCD (No Contrastive Disentanglement)",
        "use_vadr": True,
        "use_ccd": False,
        "use_iacp": True,
    },
    "no_iacp": {
        "name": "w/o IACP (No Adaptive Pruning)",
        "use_vadr": True,
        "use_ccd": True,
        "use_iacp": False,
    },
    "base_only": {
        "name": "Base Only (No Novelties)",
        "use_vadr": False,
        "use_ccd": False,
        "use_iacp": False,
    },
}


# --------------------------------------------------------------------------
# Ablation runner
# --------------------------------------------------------------------------

class AblationExperiment:
    """Runs ablation study across all configurations.

    For each ablation variant:
      1. Trains the model with the corresponding novelties enabled/disabled
      2. Evaluates on test set
      3. Collects metrics for comparison
    """

    def __init__(self, base_model_config: Dict, training_config: Dict,
                 output_dir: str = "./ablation_results"):
        self.base_config = base_model_config
        self.training_config = training_config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Use fewer seeds for ablation (can be overridden)
        if "seeds" not in self.training_config:
            self.training_config["seeds"] = [42, 123, 456]

    def run_single_ablation(self, variant_key: str, variant_config: Dict,
                            train_loader, val_loader, test_loader, tokenizer):
        """Run a single ablation variant.

        Returns:
            results: dict with aggregated metrics
        """
        logger.info(f"\n{'#'*60}")
        logger.info(f"ABLATION: {variant_config['name']}")
        logger.info(f"  VADR: {variant_config['use_vadr']}")
        logger.info(f"  CCD:  {variant_config['use_ccd']}")
        logger.info(f"  IACP: {variant_config['use_iacp']}")
        logger.info(f"{'#'*60}")

        # Build model config for this variant
        model_config = {**self.base_config}
        model_config["use_vadr"] = variant_config["use_vadr"]
        model_config["use_ccd"] = variant_config["use_ccd"]
        model_config["use_iacp"] = variant_config["use_iacp"]

        # Update checkpoint dir for this variant
        variant_train_config = {**self.training_config}
        variant_train_config["checkpoint_dir"] = os.path.join(
            self.output_dir, variant_key
        )

        # Train
        trainer = Trainer(variant_train_config)
        aggregated, all_results = trainer.train_multi_seed(
            model_config, train_loader, val_loader, test_loader, tokenizer
        )

        return {
            "variant": variant_key,
            "name": variant_config["name"],
            "config": variant_config,
            "aggregated": aggregated,
            "per_seed_results": all_results,
        }

    def run_all(self, train_loader, val_loader, test_loader, tokenizer,
                variants: Optional[List[str]] = None):
        """Run all ablation variants.

        Args:
            train_loader, val_loader, test_loader: data loaders
            tokenizer: HuggingFace tokenizer
            variants: list of variant keys to run (default: all)

        Returns:
            all_results: dict mapping variant_key → results
        """
        if variants is None:
            variants = list(ABLATION_CONFIGS.keys())

        all_results = {}
        start_time = time.time()

        for variant_key in variants:
            if variant_key not in ABLATION_CONFIGS:
                logger.warning(f"Unknown variant: {variant_key}, skipping")
                continue

            variant_config = ABLATION_CONFIGS[variant_key]
            results = self.run_single_ablation(
                variant_key, variant_config,
                train_loader, val_loader, test_loader, tokenizer
            )
            all_results[variant_key] = results

        total_time = time.time() - start_time
        logger.info(f"\nTotal ablation time: {total_time / 60:.1f} minutes")

        # Generate ablation table
        table = self.generate_ablation_table(all_results)
        logger.info(f"\n{table}")

        # Save all results
        self.save_results(all_results)

        return all_results

    def generate_ablation_table(self, all_results: Dict) -> str:
        """Generate formatted ablation comparison table.

        Returns:
            table_str: formatted string
        """
        key_metrics = [
            "keyphrase_f1", "precision", "recall", "f1",
            "coherence", "diversity", "macro_f1"
        ]

        # Header
        lines = [
            "\n" + "=" * 100,
            "ABLATION STUDY RESULTS",
            "=" * 100,
            "",
        ]

        # Column headers
        header = f"{'Variant':<35}"
        for m in key_metrics:
            header += f" | {m:>14}"
        lines.append(header)
        lines.append("-" * len(header))

        # Data rows
        for variant_key in ["full", "no_vadr", "no_ccd", "no_iacp", "base_only"]:
            if variant_key not in all_results:
                continue

            results = all_results[variant_key]
            name = results["name"]
            agg = results["aggregated"]

            row = f"{name:<35}"
            for m in key_metrics:
                if m in agg:
                    mean, std = agg[m]
                    row += f" | {mean:>6.4f}±{std:.4f}"
                else:
                    row += f" | {'N/A':>14}"
            lines.append(row)

        lines.append("=" * 100)

        # Contribution analysis
        if "full" in all_results and len(all_results) > 1:
            lines.append("\nNOVELTY CONTRIBUTIONS (Δ from full model):")
            lines.append("-" * 60)

            full_agg = all_results["full"]["aggregated"]

            for variant_key in ["no_vadr", "no_ccd", "no_iacp", "base_only"]:
                if variant_key not in all_results:
                    continue
                var_agg = all_results[variant_key]["aggregated"]
                name = all_results[variant_key]["name"]

                deltas = []
                for m in ["keyphrase_f1", "f1", "coherence"]:
                    if m in full_agg and m in var_agg:
                        delta = full_agg[m][0] - var_agg[m][0]
                        deltas.append(f"{m}: {delta:+.4f}")

                lines.append(f"  {name:<35}: {', '.join(deltas)}")

        return "\n".join(lines)

    def save_results(self, all_results: Dict):
        """Save ablation results to JSON."""
        # Convert numpy types for JSON serialization
        serializable = {}
        for key, result in all_results.items():
            serializable[key] = {
                "variant": result["variant"],
                "name": result["name"],
                "config": result["config"],
                "aggregated": {
                    k: {"mean": v[0], "std": v[1]}
                    for k, v in result["aggregated"].items()
                },
            }

        path = os.path.join(self.output_dir, "ablation_results.json")
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)

        logger.info(f"Ablation results saved to {path}")

    @staticmethod
    def significance_test(results_a: List[float], results_b: List[float],
                          test_name: str = "paired_t") -> Dict:
        """Run statistical significance test between two variants.

        Args:
            results_a: per-seed metric values for variant A
            results_b: per-seed metric values for variant B
            test_name: "paired_t" or "wilcoxon"

        Returns:
            dict with test statistic and p-value
        """
        from scipy import stats

        if len(results_a) != len(results_b) or len(results_a) < 3:
            return {"error": "Insufficient paired samples"}

        a = np.array(results_a)
        b = np.array(results_b)

        if test_name == "paired_t":
            stat, p_value = stats.ttest_rel(a, b)
        elif test_name == "wilcoxon":
            try:
                stat, p_value = stats.wilcoxon(a, b)
            except ValueError:
                stat, p_value = 0.0, 1.0
        else:
            return {"error": f"Unknown test: {test_name}"}

        return {
            "test": test_name,
            "statistic": float(stat),
            "p_value": float(p_value),
            "significant_005": p_value < 0.05,
            "significant_001": p_value < 0.01,
            "mean_diff": float(np.mean(a - b)),
        }


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def run_ablation(
    train_loader,
    val_loader,
    test_loader,
    tokenizer,
    model_config: Optional[Dict] = None,
    training_config: Optional[Dict] = None,
    output_dir: str = "./ablation_results",
    variants: Optional[List[str]] = None,
):
    """Main entry point for ablation experiments.

    Args:
        train_loader, val_loader, test_loader: data loaders
        tokenizer: HuggingFace tokenizer
        model_config: base model configuration
        training_config: training hyperparameters
        output_dir: where to save results
        variants: which variants to run (default: all)

    Returns:
        all_results: dict of ablation results
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if model_config is None:
        model_config = {}
    if training_config is None:
        training_config = {}

    experiment = AblationExperiment(model_config, training_config, output_dir)
    results = experiment.run_all(
        train_loader, val_loader, test_loader, tokenizer, variants
    )

    return results
