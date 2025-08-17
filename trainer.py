"""
trainer.py - training loop with validation, early stopping, checkpointing, and robust error handling.
"""

import os
import time
import logging
from typing import Optional

import torch
from tqdm import tqdm

LOGGER = logging.getLogger("trainer")


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion,
        device: torch.device,
        run_dir: str = "runs/default",
        grad_clip: float = 0.0,
        save_every: int = 5,
        early_stop_patience: int = 8,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)
        self.checkpoint_dir = os.path.join(self.run_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.grad_clip = float(grad_clip)
        self.save_every = int(save_every)
        self.early_stop_patience = int(early_stop_patience)

    def _train_epoch(self, loader, epoch_idx: int):
        self.model.train()
        running_loss = 0.0
        total = 0
        correct = 0
        pbar = tqdm(loader, desc=f"Train E{epoch_idx}", leave=False)
        for imgs, numeric, labels in pbar:
            imgs = imgs.to(self.device)
            numeric = numeric.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(imgs, numeric)
            loss = self.criterion(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size
            pbar.set_postfix({"loss": running_loss / total if total else 0.0, "acc": 100.0 * correct / total if total else 0.0})
        epoch_loss = running_loss / total if total else 0.0
        epoch_acc = 100.0 * correct / total if total else 0.0
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        running_loss = 0.0
        total = 0
        correct = 0
        for imgs, numeric, labels in loader:
            imgs = imgs.to(self.device)
            numeric = numeric.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(imgs, numeric)
            loss = self.criterion(logits, labels)
            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size
        val_loss = running_loss / total if total else 0.0
        val_acc = 100.0 * correct / total if total else 0.0
        return val_loss, val_acc

    def save_checkpoint(self, name: str = "best_checkpoint.pth", extra: Optional[dict] = None):
        path = os.path.join(self.checkpoint_dir, name)
        state = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        if extra:
            state.update(extra)
        torch.save(state, path)
        LOGGER.info("Saved checkpoint: %s", path)
        return path

    def load_checkpoint(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
        if "optimizer_state" in state:
            try:
                self.optimizer.load_state_dict(state["optimizer_state"])
            except Exception:
                LOGGER.warning("Optimizer state could not be restored (shape mismatch or missing tensors)")

    def fit(self, train_loader, val_loader, epochs: int = 30):
        best_val = float("inf")
        no_improve = 0
        best_path = None
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self._train_epoch(train_loader, epoch)
            val_loss, val_acc = self._validate(val_loader)
            t1 = time.time()

            LOGGER.info("Epoch %d | train_loss=%.4f train_acc=%.2f | val_loss=%.4f val_acc=%.2f | time=%.1fs",
                        epoch, train_loss, train_acc, val_loss, val_acc, t1 - t0)

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                no_improve = 0
                best_path = self.save_checkpoint("best_checkpoint.pth", extra={"val_loss": val_loss, "epoch": epoch})
            else:
                no_improve += 1
                LOGGER.info("No improvement (%d/%d)", no_improve, self.early_stop_patience)
                if no_improve >= self.early_stop_patience:
                    LOGGER.info("Early stopping after %d epochs without improvement", no_improve)
                    break

            if epoch % self.save_every == 0:
                self.save_checkpoint(f"model_epoch_{epoch}.pth", extra={"epoch": epoch})
        return best_path
