"""
=============================================================================
 E-NeuKey: READY-TO-RUN SCRIPT
=============================================================================

 HOW TO USE:
   1. Edit the DATASET_PATH below to your actual file location
   2. Run this file directly in your IDE (PyCharm / VS Code / Jupyter)
      - PyCharm:  Right-click → Run 'run_eneukey'
      - VS Code:  Click the ▶ play button (top-right)
      - Jupyter:  Copy into a cell and run
   3. That's it — no terminal commands needed!

 YOUR DATASET FORMAT (.txt):
   The loader auto-detects format. Your .txt file should have one tweet
   per line. Example:
     AI is transforming healthcare in 2025
     Breaking news: new climate policy announced
     Just launched our startup product today!
=============================================================================
"""

import os
import sys
import logging

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  >>>  EDIT THESE SETTINGS  <<<                                      ║
# ╚══════════════════════════════════════════════════════════════════════╝

# --- YOUR DATASET PATH (use forward slashes or raw string) ---
DATASET_PATH = r"E:/Presentation_journal_work/clean_data/tweets_dataset.txt"

# --- WHAT TO RUN ---
MODE = "train"          # "train" = full training, "ablation" = novelty ablation study

# --- HARDWARE ---
DEVICE = "cuda"         # "cuda" for GPU, "cpu" if no GPU available

# --- QUICK TEST? Set max_docs to a small number (e.g. 500) for a fast test run ---
MAX_DOCS = None         # None = use all documents, or set e.g. 500 for quick test

# --- TRAINING SETTINGS ---
BATCH_SIZE = 16         # reduce to 8 if you get CUDA out-of-memory
MAX_LENGTH = 128        # max token length per document
NUM_EPOCHS = 50         # paper uses 50; set 5-10 for quick test
NUM_SEEDS = 5           # paper uses 5; set 1 for quick test
LEARNING_RATE = 2e-5

# --- OUTPUT ---
OUTPUT_DIR = "./e_neukey_results"

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  DO NOT EDIT BELOW THIS LINE (unless you know what you're doing)    ║
# ╚══════════════════════════════════════════════════════════════════════╝

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    # ---- Step 0: Validate path ----
    if not os.path.exists(DATASET_PATH):
        print(f"\n{'='*60}")
        print(f"  ERROR: Dataset file not found!")
        print(f"  Path: {DATASET_PATH}")
        print(f"\n  Please check:")
        print(f"    1. The file exists at that location")
        print(f"    2. The path uses forward slashes (/) or raw string r'...'")
        print(f"    3. No typos in the filename")
        print(f"{'='*60}\n")
        return

    file_size = os.path.getsize(DATASET_PATH)
    print(f"\n  Dataset found: {DATASET_PATH}")
    print(f"  File size: {file_size / 1024:.1f} KB")

    # ---- Step 1: Import modules ----
    print("\n[1/7] Importing modules...")
    import torch
    import numpy as np

    # Add the e_neukey package to path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    from data_preprocessing import (
        StatisticalFeatureComputer, load_twitter,
        generate_pseudo_keyphrases, build_dataloaders
    )
    from model import ENeuKey
    from training import run_training
    from ablation import run_ablation
    from evaluation import ENeuKeyEvaluator

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ---- Step 2: Load dataset ----
    print(f"\n[2/7] Loading dataset from: {DATASET_PATH}")
    documents = load_twitter(DATASET_PATH, max_docs=MAX_DOCS)

    if not documents:
        print("\n  ERROR: No documents loaded! Check your file format.")
        print("  Expected: one tweet/text per line in the .txt file")
        return

    print(f"  Loaded {len(documents)} documents")
    print(f"  Sample: \"{documents[0]['text'][:80]}...\"")

    # ---- Step 3: Generate pseudo-keyphrases ----
    print("\n[3/7] Generating TF-IDF pseudo-keyphrases...")
    documents = generate_pseudo_keyphrases(documents, top_k=5)

    n_with_kp = sum(1 for d in documents if d["keyphrases"])
    print(f"  {n_with_kp}/{len(documents)} documents have keyphrases")
    if documents[0]["keyphrases"]:
        print(f"  Sample keyphrases: {documents[0]['keyphrases'][:5]}")

    # ---- Step 4: Compute statistical features ----
    print("\n[4/7] Computing TF-IDF and PMI features...")
    stat_computer = StatisticalFeatureComputer()
    stat_computer.fit([d["text"] for d in documents])

    # ---- Step 5: Load tokenizer and build dataloaders ----
    print("\n[5/7] Loading BERT tokenizer and building dataloaders...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    train_loader, val_loader, test_loader = build_dataloaders(
        documents, tokenizer, stat_computer,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
    )

    print(f"  Train: {len(train_loader.dataset)} docs ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_loader.dataset)} docs ({len(val_loader)} batches)")
    print(f"  Test:  {len(test_loader.dataset)} docs ({len(test_loader)} batches)")

    # ---- Step 6: Configure model ----
    print("\n[6/7] Configuring E-NeuKey model...")

    model_config = {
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

    seeds = [42, 123, 456, 789, 1024][:NUM_SEEDS]

    training_config = {
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "warmup_epochs": 3,
        "patience": 10,
        "seeds": seeds,
        "checkpoint_dir": os.path.join(OUTPUT_DIR, "checkpoints"),
        "log_interval": 50,
        "initial_temp": 5.0,
        "min_temp": 0.1,
        "anneal_rate": 0.003,
        "device": str(device),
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

    # Quick model summary
    temp_model = ENeuKey(model_config)
    total_params = sum(p.numel() for p in temp_model.parameters())
    trainable_params = sum(p.numel() for p in temp_model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Novelties: VADR={model_config['use_vadr']}, "
          f"CCD={model_config['use_ccd']}, IACP={model_config['use_iacp']}")
    print(f"  Seeds: {seeds}")
    print(f"  Epochs: {NUM_EPOCHS}")
    del temp_model

    # ---- Step 7: Run! ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if MODE == "train":
        print(f"\n[7/7] Starting training ({NUM_EPOCHS} epochs × {NUM_SEEDS} seeds)...")
        print(f"  Results will be saved to: {OUTPUT_DIR}")
        print("=" * 60)

        results = run_training(
            train_loader, val_loader, test_loader, tokenizer,
            model_config, training_config
        )

        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE!")
        print("=" * 60)
        print(f"\n  Checkpoints:  {training_config['checkpoint_dir']}")
        print(f"  Results:      {OUTPUT_DIR}")
        print("\n  Aggregated Results (mean ± std across seeds):")
        for key, (mean, std) in results.items():
            print(f"    {key:30s}: {mean:.4f} ± {std:.4f}")

    elif MODE == "ablation":
        print(f"\n[7/7] Starting ablation study (5 variants × {NUM_SEEDS} seeds)...")
        print(f"  Results will be saved to: {os.path.join(OUTPUT_DIR, 'ablation')}")
        print("=" * 60)

        results = run_ablation(
            train_loader, val_loader, test_loader, tokenizer,
            model_config, training_config,
            output_dir=os.path.join(OUTPUT_DIR, "ablation")
        )

        print("\n" + "=" * 60)
        print("  ABLATION STUDY COMPLETE!")
        print("=" * 60)

    print("\nDone!")


if __name__ == "__main__":
    main()
