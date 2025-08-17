"""
dataset.py - MultiModalDataset with safe error handling and per-split usage.

Features:
 - Accepts a full DataFrame + indices to produce a per-split view (no copying the source file).
 - Accepts label mapping (train-derived) and numeric scaler stats (train-derived).
 - Strict mode: when enabled, missing images or unseen labels raise errors; otherwise warnings are logged and fallback behavior used.
"""

from typing import List, Optional, Sequence, Dict, Any, Tuple
import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
import logging

LOGGER = logging.getLogger("dataset")


class MultiModalDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        indices: Optional[Sequence[int]],
        img_root: str,
        filename_col: str = "filename",
        label_col: str = "label",
        label_to_idx: Optional[Dict[Any, int]] = None,
        numeric_cols: Optional[List[str]] = None,
        numeric_mean: Optional[np.ndarray] = None,
        numeric_std: Optional[np.ndarray] = None,
        transform: Optional[T.Compose] = None,
        strict: bool = False,
    ):
        if indices is not None:
            self.df = df.iloc[list(indices)].reset_index(drop=True)
        else:
            self.df = df.copy().reset_index(drop=True)

        self.img_root = img_root
        self.filename_col = filename_col
        self.label_col = label_col
        self.transform = transform
        self.strict = strict

        if numeric_cols is None:
            self.numeric_cols = [c for c in self.df.columns if c not in (self.filename_col, self.label_col)]
        else:
            self.numeric_cols = list(numeric_cols)

        self.numeric_mean = None if numeric_mean is None else np.asarray(numeric_mean, dtype=np.float32)
        self.numeric_std = None if numeric_std is None else np.asarray(numeric_std, dtype=np.float32)

        self.label_to_idx = label_to_idx  # expected to be built from train only

        LOGGER.info("Initialized MultiModalDataset with %d samples; img_root=%s; strict=%s",
                    len(self.df), self.img_root, self.strict)

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, fname: str) -> torch.Tensor:
        path = os.path.join(self.img_root, fname)
        if not os.path.isfile(path):
            msg = f"Image not found: {path}"
            if self.strict:
                LOGGER.error(msg)
                raise FileNotFoundError(msg)
            else:
                LOGGER.warning(msg + " — returning a zero tensor placeholder.")
                # Return a black image placeholder (3xH xW) of size 224x224 (or unit)
                placeholder = Image.new("RGB", (224, 224), color=(0, 0, 0))
                return T.ToTensor()(placeholder)
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            return self.transform(img)
        return T.ToTensor()(img)

    def _get_numeric(self, row: pd.Series) -> torch.Tensor:
        if len(self.numeric_cols) == 0:
            return torch.zeros(0, dtype=torch.float32)
        vals = row[self.numeric_cols].to_numpy(dtype=np.float32)
        if self.numeric_mean is not None and self.numeric_std is not None:
            vals = (vals - self.numeric_mean) / (self.numeric_std + 1e-12)
        return torch.from_numpy(vals.astype(np.float32))

    def _map_label(self, raw_label: Any) -> int:
        if self.label_to_idx is None:
            try:
                return int(raw_label)
            except Exception as e:
                msg = f"LabelToIdx missing and label not int: {raw_label}"
                if self.strict:
                    LOGGER.error(msg)
                    raise ValueError(msg)
                LOGGER.warning(msg + " — coercing to 0")
                return 0
        if raw_label not in self.label_to_idx:
            msg = f"Unseen label in dataset: {raw_label}"
            if self.strict:
                LOGGER.error(msg)
                raise ValueError(msg)
            LOGGER.warning(msg + " — mapping to 0 (fallback)")
            return 0
        return int(self.label_to_idx[raw_label])

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_tensor = self._load_image(row[self.filename_col])
        numeric_tensor = self._get_numeric(row)
        label_int = self._map_label(row[self.label_col])
        return img_tensor, numeric_tensor, torch.tensor(label_int, dtype=torch.long)
