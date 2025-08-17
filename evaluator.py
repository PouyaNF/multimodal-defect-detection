"""
evaluator.py - evaluation utilities and metrics
"""

import logging
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

LOGGER = logging.getLogger("evaluator")


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []
    for imgs, numeric, labels in loader:
        imgs = imgs.to(device)
        numeric = numeric.to(device)
        labels = labels.to(device)
        logits = model(imgs, numeric)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    if len(all_preds) == 0:
        LOGGER.warning("Empty loader passed to evaluate()")
        return {}
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    metrics = {"accuracy": acc, "precision": float(p), "recall": float(r), "f1": float(f1)}
    LOGGER.info("Evaluation metrics: %s", metrics)
    return metrics
