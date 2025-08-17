"""
main.py - Entrypoint for training/testing multimodal defect detector.

Key features:
 - load & validate config
 - robust logging & error handling
 - stratified train/val/test split (train-derived label map)
 - per-split datasets (no shared transform)
 - numeric scaling fit on train only (no leakage)
 - class weights, label smoothing, early stopping, grad clipping
 - persist metadata and best checkpoint
"""

import argparse
import json
import os
import sys
import time
from typing import Tuple, Dict, Any
import torch
import numpy as np

from logging_config import setup_logging, get_logger
from utils import (
    load_config,
    validate_config,
    load_csv_to_df,
    stratified_train_val_test_split,
    fit_standard_scaler_on_indices,
    compute_class_weights_from_labels,
    set_seed,
)
from image_transforms import get_train_transform, get_test_transform
from dataset import MultiModalDataset
from model import build_multimodal_model
from trainer import Trainer
from evaluator import evaluate

LOGGER = get_logger("main")

# function to parse command line arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/test multimodal defect detector")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    parser.add_argument("--run-dir", type=str, default="runs/default", help="Directory to save outputs and checkpoints")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cpu' or 'cuda')")
    parser.add_argument("--strict", action="store_true", help="Strict mode: fail on missing images or unseen labels")
    return parser.parse_args()   

# function to prepare directories for saving outputs and checkpoints
def prepare_directories(run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)


def build_label_maps_from_train(y_train: np.ndarray) -> Tuple[Dict[Any, int], Dict[int, Any]]:
    unique_train = sorted(np.unique(y_train).tolist())
    label_to_idx = {lab: i for i, lab in enumerate(unique_train)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}
    return label_to_idx, idx_to_label


def main():
    args = parse_args()
    setup_logging(log_dir=os.path.join(args.run_dir, "logs"), console_level="INFO")  #  (INFO, WARNING, ERROR, CRITICAL)

    try:
        cfg = load_config(args.config)
    except Exception as e:
        LOGGER.exception("Failed to load config: %s", e)
        sys.exit(2)

    try:
        validate_config(cfg) # check if the config file is valid
    except Exception as e:
        LOGGER.exception("Invalid config: %s", e)
        sys.exit(2)

    prepare_directories(args.run_dir)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    LOGGER.info("Using device: %s", device)

    # reproducibility
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    # load CSV
    try:
        df = load_csv_to_df(cfg["data"]["csv_path"])
    except Exception as e:
        LOGGER.exception("Failed to load CSV at %s: %s", cfg["data"]["csv_path"], e)
        sys.exit(3)

    filename_col = cfg["data"].get("filename_col", "filename")
    label_col = cfg["data"].get("label_col", "label")

    if filename_col not in df.columns or label_col not in df.columns:
        LOGGER.error("CSV missing required columns. Found columns: %s", df.columns.tolist())
        sys.exit(3)

    # stratified splits
    y = df[label_col].to_numpy()
    train_idx, val_idx, test_idx = stratified_train_val_test_split(
        y, val_ratio=cfg["data"].get("val_ratio", 0.1), test_ratio=cfg["data"].get("test_ratio", 0.2), seed=seed
    )
    LOGGER.info("Split sizes: train=%d val=%d test=%d", len(train_idx), len(val_idx), len(test_idx))

    # label maps from TRAIN only
    label_to_idx, idx_to_label = build_label_maps_from_train(y[train_idx])
    num_classes = len(label_to_idx)
    LOGGER.info("Label map (train-derived): %s", label_to_idx)

    # numeric scaler fit on TRAIN only
    exclude_cols = [filename_col, label_col]
    numeric_mean, numeric_std, numeric_cols = fit_standard_scaler_on_indices(df=df, indices=train_idx, exclude_cols=exclude_cols)
    LOGGER.info("Numeric columns detected: %s", numeric_cols)

    # transforms (each split has its own transform)
    train_transform = get_train_transform(cfg.get("transforms", {}))
    test_transform = get_test_transform(cfg.get("transforms", {}))

    # create per-split datasets
    strict_mode = args.strict
    train_ds = MultiModalDataset(
        df=df,
        indices=train_idx,
        img_root=cfg["data"]["img_root"],
        filename_col=filename_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        numeric_cols=numeric_cols,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        transform=train_transform,
        strict=strict_mode,
    )
    val_ds = MultiModalDataset(
        df=df,
        indices=val_idx,
        img_root=cfg["data"]["img_root"],
        filename_col=filename_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        numeric_cols=numeric_cols,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        transform=test_transform,
        strict=strict_mode,
    )
    test_ds = MultiModalDataset(
        df=df,
        indices=test_idx,
        img_root=cfg["data"]["img_root"],
        filename_col=filename_col,
        label_col=label_col,
        label_to_idx=label_to_idx,
        numeric_cols=numeric_cols,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        transform=test_transform,
        strict=strict_mode,
    )

    # dataloaders
    import torch.utils.data as data
    dl_params = {
        "batch_size": int(cfg["training"].get("batch_size", 32)),
        "num_workers": int(cfg["training"].get("num_workers", 4)),
        "pin_memory": bool(device.type == "cuda"),
    }
    train_loader = data.DataLoader(train_ds, shuffle=True, drop_last=False, **dl_params)
    val_loader = data.DataLoader(val_ds, shuffle=False, drop_last=False, **dl_params)
    test_loader = data.DataLoader(test_ds, shuffle=False, drop_last=False, **dl_params)

    # build model
    num_numeric = len(numeric_cols) 
    model = build_multimodal_model(num_numeric_features=num_numeric, num_classes=num_classes)
    model.to(device)

    # compute class weights (from TRAIN only) if configured
    use_class_weights = bool(cfg["training"].get("use_class_weights", True))
    class_weights = None
    if use_class_weights and num_classes > 1:
        class_weights_np = compute_class_weights_from_labels(
            [df.iloc[i][label_col] for i in train_idx], label_to_idx
        )
        import torch as _torch
        class_weights = _torch.tensor(class_weights_np, dtype=_torch.float32).to(device)
        LOGGER.info("Computed class weights: %s", class_weights_np.tolist())

    import torch.nn as nn
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(cfg["training"].get("label_smoothing", 0.0)))

    import torch.optim as optim
    optimizer = optim.AdamW(model.parameters(), lr=float(cfg["training"].get("lr", 1e-3)), weight_decay=float(cfg["training"].get("weight_decay", 1e-4)))

    # trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dir=args.run_dir,
        grad_clip=float(cfg["training"].get("grad_clip", 0.0)),
        save_every=int(cfg["training"].get("save_every", 5)),
        early_stop_patience=int(cfg["training"].get("early_stop_patience", 8)),
    )

    # train
    start_time = time.time()
    try:
        best_checkpoint_path = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=int(cfg["training"].get("epochs", 30)))
    except Exception as e:
        LOGGER.exception("Training failed: %s", e)
        sys.exit(4)
    elapsed = time.time() - start_time
    LOGGER.info("Training finished in %.1f seconds", elapsed)

    # persist metadata
    metadata = {
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "numeric_cols": numeric_cols,
        "numeric_mean": numeric_mean.tolist() if hasattr(numeric_mean, "tolist") else [],
        "numeric_std": numeric_std.tolist() if hasattr(numeric_std, "tolist") else [],
        "config": cfg,
    }
    meta_path = os.path.join(args.run_dir, "metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    LOGGER.info("Saved metadata to %s", meta_path)

    # load best checkpoint and evaluate on test
    if best_checkpoint_path and os.path.exists(best_checkpoint_path):
        trainer.load_checkpoint(best_checkpoint_path)
        LOGGER.info("Loaded best checkpoint: %s", best_checkpoint_path)
    else:
        LOGGER.warning("No best checkpoint found; evaluating current model state.")

    test_metrics = evaluate(model, test_loader, device)
    LOGGER.info("Final TEST metrics: %s", test_metrics)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # fallback: ensure uncaught exceptions are logged
        LOGGER = get_logger("fatal")
        LOGGER.exception("Fatal error in main.")
        sys.exit(10)
