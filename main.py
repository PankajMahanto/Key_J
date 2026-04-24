"""
=============================================================================
E-NeuKey: Main Entry Point
=============================================================================

Usage:
  python main.py --mode train --dataset 20newsgroups
  python main.py --mode ablation --dataset twitter --data_path ./data/twitter.json
  python main.py --mode evaluate --checkpoint ./checkpoints/best_model_seed42.pt
"""

import argparse
import logging
import json
import os
import sys

import torch
import numpy as np

from data_preprocessing import (
    StatisticalFeatureComputer, load_20newsgroups, load_bbc_news,
    load_twitter, generate_pseudo_keyphrases, build_dataloaders
)
from model import ENeuKey
from training import run_training
from ablation import run_ablation
from evaluation import ENeuKeyEvaluator

logger = logging.getLogger(__name__)


def get_default_model_config():
    return {
        "pretrained_model": "bert-base-uncased",
        "hidden_dim": 768,
        "stat_dim": 6,
        "caps_dim": 16,
        "num_caps": 32,
        "out_caps_num": 2,
        "out_caps_dim": 32,
        "latent_dim": 64,
        "num_heads": 4,
        "routing_iterations": 3,
        "freeze_layers": 8,
        "dropout": 0.1,
        "vadr_temperature": 0.5,
        "ccd_temperature": 0.07,
        "ccd_queue_size": 4096,
        "iacp_beta": 0.01,
        "iacp_min_active_ratio": 0.3,
        "projection_dim": 128,
        "num_feature_layers": 4,
        "use_vadr": True,
        "use_ccd": True,
        "use_iacp": True,
    }


def get_default_training_config():
    return {
        "num_epochs": 50,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "warmup_epochs": 3,
        "patience": 10,
        "seeds": [42, 123, 456, 789, 1024],
        "checkpoint_dir": "./checkpoints",
        "log_interval": 50,
        "initial_temp": 5.0,
        "min_temp": 0.1,
        "anneal_rate": 0.003,
        "accumulation_steps": 2,
        "swa_start_epoch": None,
        "swa_lr": 1e-5,
        "loss_config": {
            "lambda_ce": 1.0,
            "lambda_recon": 1.0,
            "lambda_kl": 0.1,
            "lambda_relevance": 0.5,
            "lambda_diversity": 0.3,
            "lambda_coherence": 0.2,
            "lambda_vadr": 0.05,
            "lambda_ccd": 0.1,
            "lambda_iacp": 0.05,
            "lambda_entropy": 0.01,
            "kl_annealing_steps": 5000,
            "keyphrase_class_weight": 3.0,
            "diversity_margin": 0.5,
            "target_coherence": 0.5,
            "novelty_warmup_epochs": 5,
        },
    }


def load_dataset(args):
    """Load dataset based on args."""
    if args.dataset == "20newsgroups":
        documents = load_20newsgroups(max_docs=args.max_docs)
    elif args.dataset == "bbc":
        if not args.data_path:
            raise ValueError("--data_path required for BBC dataset")
        documents = load_bbc_news(args.data_path, max_docs=args.max_docs)
    elif args.dataset == "twitter":
        if not args.data_path:
            raise ValueError("--data_path required for Twitter dataset")
        documents = load_twitter(args.data_path, max_docs=args.max_docs)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    logger.info(f"Loaded {len(documents)} documents from {args.dataset}")

    # Generate pseudo-keyphrases for unlabeled documents
    documents = generate_pseudo_keyphrases(documents, top_k=5)

    return documents


def main():
    parser = argparse.ArgumentParser(description="E-NeuKey Keyphrase Extraction")
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "ablation", "evaluate"],
                        help="Run mode")
    parser.add_argument("--dataset", type=str, default="20newsgroups",
                        choices=["20newsgroups", "bbc", "twitter"],
                        help="Dataset to use")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to dataset (for BBC/Twitter)")
    parser.add_argument("--max_docs", type=int, default=None,
                        help="Max documents to load (for debugging)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint path for evaluation")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to JSON config file")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu)")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load configs
    model_config = get_default_model_config()
    training_config = get_default_training_config()

    if args.config:
        with open(args.config, "r") as f:
            custom = json.load(f)
            model_config.update(custom.get("model", {}))
            training_config.update(custom.get("training", {}))

    # Override from CLI
    training_config["num_epochs"] = args.num_epochs
    training_config["learning_rate"] = args.lr
    training_config["checkpoint_dir"] = os.path.join(args.output_dir, "checkpoints")

    if args.device:
        training_config["device"] = args.device

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_config["pretrained_model"])

    if args.mode == "evaluate" and args.checkpoint:
        # Load checkpoint and evaluate
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = ENeuKey(ckpt["config"])
        model.load_state_dict(ckpt["model_state"])

        device = torch.device(
            training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        model = model.to(device)

        documents = load_dataset(args)
        stat_computer = StatisticalFeatureComputer()
        stat_computer.fit([d["text"] for d in documents])

        _, _, test_loader = build_dataloaders(
            documents, tokenizer, stat_computer,
            batch_size=args.batch_size, max_length=args.max_length
        )

        evaluator = ENeuKeyEvaluator(model, tokenizer, device)
        metrics = evaluator.evaluate(test_loader)
        print(ENeuKeyEvaluator.format_metrics(metrics))
        return

    # Load data
    documents = load_dataset(args)

    # Fit statistical features
    stat_computer = StatisticalFeatureComputer()
    stat_computer.fit([d["text"] for d in documents])

    # Build dataloaders
    train_loader, val_loader, test_loader = build_dataloaders(
        documents, tokenizer, stat_computer,
        batch_size=args.batch_size, max_length=args.max_length
    )

    logger.info(f"Train: {len(train_loader.dataset)} | "
                f"Val: {len(val_loader.dataset)} | "
                f"Test: {len(test_loader.dataset)}")

    if args.mode == "train":
        results = run_training(
            train_loader, val_loader, test_loader, tokenizer,
            model_config, training_config
        )
        logger.info("Training complete!")

    elif args.mode == "ablation":
        results = run_ablation(
            train_loader, val_loader, test_loader, tokenizer,
            model_config, training_config,
            output_dir=os.path.join(args.output_dir, "ablation")
        )
        logger.info("Ablation study complete!")


if __name__ == "__main__":
    main()
