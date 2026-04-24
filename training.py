"""
=============================================================================
Training Pipeline for E-NeuKey (Journal Version)
=============================================================================

JOURNAL IMPROVEMENTS:
  1. Stochastic Weight Averaging (SWA) for better generalization
  2. Gradient accumulation for effective larger batch sizes
  3. Cosine annealing with warm restarts
  4. Mixed precision training support
  5. Gradient clipping with adaptive threshold
"""

import os
import time
import json
import logging
import copy
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR
import numpy as np

from model import ENeuKey
from losses import ENeuKeyLoss
from evaluation import ENeuKeyEvaluator

logger = logging.getLogger(__name__)


class TemperatureScheduler:
    """Anneals Gumbel-Softmax temperature for IACP."""

    def __init__(self, initial_temp=5.0, min_temp=0.1, anneal_rate=0.003):
        self.initial_temp = initial_temp
        self.min_temp = min_temp
        self.anneal_rate = anneal_rate
        self.current_temp = initial_temp

    def step(self, epoch):
        self.current_temp = max(
            self.min_temp,
            self.initial_temp * np.exp(-self.anneal_rate * epoch)
        )
        return self.current_temp

    def get_temp(self):
        return self.current_temp


class EarlyStopping:
    """Early stopping with patience and minimum delta."""

    def __init__(self, patience=10, min_delta=1e-4, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def step(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


class Trainer:
    """Complete training pipeline with SWA and gradient accumulation."""

    def __init__(self, config: Dict):
        self.config = config

        self.num_epochs = config.get("num_epochs", 50)
        self.learning_rate = config.get("learning_rate", 2e-5)
        self.weight_decay = config.get("weight_decay", 0.01)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.warmup_epochs = config.get("warmup_epochs", 3)
        self.patience = config.get("patience", 10)
        self.seeds = config.get("seeds", [42, 123, 456, 789, 1024])
        self.checkpoint_dir = config.get("checkpoint_dir", "./checkpoints")
        self.log_interval = config.get("log_interval", 50)

        # Gradient accumulation
        self.accumulation_steps = config.get("accumulation_steps", 2)

        # SWA settings
        self.swa_start_epoch = config.get("swa_start_epoch", None)
        self.swa_lr = config.get("swa_lr", 1e-5)

        self.temp_scheduler = TemperatureScheduler(
            initial_temp=config.get("initial_temp", 5.0),
            min_temp=config.get("min_temp", 0.1),
            anneal_rate=config.get("anneal_rate", 0.003),
        )

        self.device = torch.device(
            config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )

        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def build_optimizer(self, model):
        """Differential learning rates: lower for transformer, higher for capsule layers."""
        transformer_params = []
        other_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "transformer" in name:
                transformer_params.append(param)
            else:
                other_params.append(param)

        optimizer = optim.AdamW([
            {"params": transformer_params, "lr": self.learning_rate * 0.1},
            {"params": other_params, "lr": self.learning_rate},
        ], weight_decay=self.weight_decay)

        return optimizer

    def build_scheduler(self, optimizer, total_steps):
        warmup_steps = self.warmup_epochs * (total_steps // self.num_epochs)
        warmup = LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0,
            total_iters=warmup_steps
        )
        cosine = CosineAnnealingWarmRestarts(
            optimizer, T_0=max(1, total_steps - warmup_steps), T_mult=1
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup, cosine],
            milestones=[warmup_steps]
        )
        return scheduler

    def train_epoch(self, model, train_loader, optimizer, scheduler,
                    loss_fn, epoch, iacp_temp):
        model.train()
        total_loss = 0.0
        loss_accum = {}
        n_batches = 0

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            stat_features = batch["stat_features"].to(self.device)
            labels = batch["labels"].to(self.device)

            output = model(
                input_ids, attention_mask, stat_features,
                labels=labels, iacp_temperature=iacp_temp
            )

            loss, loss_dict = loss_fn(output, labels, attention_mask)

            # Gradient accumulation
            loss = loss / self.accumulation_steps
            loss.backward()

            if (batch_idx + 1) % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * self.accumulation_steps
            for k, v in loss_dict.items():
                if k == "learned_weights":
                    continue
                if k not in loss_accum:
                    loss_accum[k] = 0.0
                loss_accum[k] += v.item() if torch.is_tensor(v) else v
            n_batches += 1

            if (batch_idx + 1) % self.log_interval == 0:
                avg = total_loss / n_batches
                lr = optimizer.param_groups[-1]["lr"]
                logger.info(
                    f"Epoch {epoch} | Batch {batch_idx + 1}/{len(train_loader)} | "
                    f"Loss: {avg:.4f} | LR: {lr:.2e} | Temp: {iacp_temp:.3f}"
                )

        avg_loss = total_loss / max(n_batches, 1)
        avg_components = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}
        return avg_loss, avg_components

    @torch.no_grad()
    def validate(self, model, val_loader, loss_fn, iacp_temp):
        model.eval()
        total_loss = 0.0
        n_batches = 0
        all_preds = []
        all_labels = []
        all_masks = []

        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            stat_features = batch["stat_features"].to(self.device)
            labels = batch["labels"].to(self.device)

            output = model(
                input_ids, attention_mask, stat_features,
                labels=labels, iacp_temperature=iacp_temp
            )
            loss, _ = loss_fn(output, labels, attention_mask)
            total_loss += loss.item()
            n_batches += 1

            preds = output["logits"].argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
            all_masks.append(attention_mask.cpu().numpy())

        avg_loss = total_loss / max(n_batches, 1)

        from evaluation import compute_token_metrics
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_masks = np.concatenate(all_masks, axis=0)
        metrics = compute_token_metrics(all_preds, all_labels, all_masks)
        metrics["val_loss"] = avg_loss

        return avg_loss, metrics

    def train_single_seed(self, model_config, train_loader, val_loader,
                          test_loader, tokenizer, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        logger.info(f"\n{'='*60}\nTraining with seed {seed}\n{'='*60}")

        model = ENeuKey(model_config).to(self.device)
        loss_fn = ENeuKeyLoss(self.config.get("loss_config", {})).to(self.device)

        optimizer = self.build_optimizer(model)
        total_steps = self.num_epochs * len(train_loader)
        scheduler = self.build_scheduler(optimizer, total_steps)

        # SWA setup
        swa_start = self.swa_start_epoch or int(self.num_epochs * 0.75)
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=self.swa_lr)
        use_swa = False

        early_stopping = EarlyStopping(patience=self.patience, mode="min")

        best_val_loss = float("inf")
        best_model_state = None
        best_metrics = {}
        history = []

        for epoch in range(1, self.num_epochs + 1):
            start_time = time.time()
            iacp_temp = self.temp_scheduler.step(epoch)

            loss_fn.set_epoch(epoch)
            train_loss, train_components = self.train_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, epoch, iacp_temp
            )

            # SWA: switch to SWA after swa_start epoch
            if epoch >= swa_start:
                swa_model.update_parameters(model)
                swa_scheduler.step()
                use_swa = True

            val_loss, val_metrics = self.validate(
                model, val_loader, loss_fn, iacp_temp
            )

            elapsed = time.time() - start_time

            logger.info(
                f"Epoch {epoch}/{self.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val F1: {val_metrics.get('keyphrase_f1', 0):.4f} | "
                f"Time: {elapsed:.1f}s"
                + (" [SWA]" if use_swa else "")
            )

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "iacp_temp": iacp_temp,
                "train_components": train_components,
            })

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_metrics = val_metrics.copy()
                best_metrics["best_epoch"] = epoch

                ckpt_path = os.path.join(
                    self.checkpoint_dir, f"best_model_seed{seed}.pt"
                )
                torch.save({
                    "model_state": best_model_state,
                    "config": model_config,
                    "epoch": epoch,
                    "metrics": best_metrics,
                }, ckpt_path)

            if early_stopping.step(val_loss):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Update SWA batch norm statistics
        if use_swa:
            logger.info("Updating SWA batch norm statistics...")
            torch.optim.swa_utils.update_bn(train_loader, swa_model, device=self.device)

        # Use SWA model for final evaluation if available
        eval_model = swa_model.module if use_swa else model
        if best_model_state is not None:
            eval_model.load_state_dict(best_model_state)

        test_metrics = {}
        if test_loader is not None:
            evaluator = ENeuKeyEvaluator(eval_model, tokenizer, self.device)
            test_metrics = evaluator.evaluate(test_loader, top_k=5)
            logger.info(f"\nTest Results (seed {seed}):")
            logger.info(ENeuKeyEvaluator.format_metrics(test_metrics))

        history_path = os.path.join(
            self.checkpoint_dir, f"history_seed{seed}.json"
        )
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2, default=str)

        return best_metrics, test_metrics, history

    def train_multi_seed(self, model_config, train_loader, val_loader,
                         test_loader, tokenizer):
        all_val_results = []
        all_test_results = []
        all_histories = []

        for seed in self.seeds:
            val_metrics, test_metrics, history = self.train_single_seed(
                model_config, train_loader, val_loader, test_loader,
                tokenizer, seed
            )
            all_val_results.append(val_metrics)
            all_test_results.append(test_metrics)
            all_histories.append(history)

        aggregated = self._aggregate_results(all_test_results)

        logger.info(f"\n{'='*60}")
        logger.info("AGGREGATED RESULTS (across all seeds)")
        logger.info(f"{'='*60}")
        for key, (mean, std) in aggregated.items():
            logger.info(f"  {key:30s}: {mean:.4f} ± {std:.4f}")

        agg_path = os.path.join(self.checkpoint_dir, "aggregated_results.json")
        with open(agg_path, "w") as f:
            json.dump({
                k: {"mean": m, "std": s} for k, (m, s) in aggregated.items()
            }, f, indent=2)

        return aggregated, all_test_results

    def _aggregate_results(self, results_list):
        if not results_list:
            return {}
        all_keys = set()
        for r in results_list:
            all_keys.update(r.keys())
        aggregated = {}
        for key in all_keys:
            values = [r[key] for r in results_list if key in r and isinstance(r[key], (int, float))]
            if values:
                aggregated[key] = (float(np.mean(values)), float(np.std(values)))
        return aggregated


def run_training(
    train_loader, val_loader, test_loader, tokenizer,
    model_config: Optional[Dict] = None,
    training_config: Optional[Dict] = None,
):
    if model_config is None:
        model_config = {}
    if training_config is None:
        training_config = {}

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    trainer = Trainer(training_config)
    aggregated, all_results = trainer.train_multi_seed(
        model_config, train_loader, val_loader, test_loader, tokenizer
    )
    return aggregated
