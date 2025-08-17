"""
utils.py - helper utilities

Includes:
 - config loader & validator
 - splitting utilities (stratified train/val/test)
 - scaler fit on indices (train-only)
 - class weight computation
 - seeding & basic IO helpers
"""

import os
import random
from typing import Tuple, Sequence, List, Dict, Any

import yaml
import numpy as np
import pandas as pd
import logging

LOGGER = logging.getLogger("utils")

# function to load the config file
def load_config(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh) 
    return cfg

# function to validate the config file
def validate_config(cfg: Dict[str, Any]) -> None:
    if "data" not in cfg or "csv_path" not in cfg["data"] or "img_root" not in cfg["data"]:
        raise ValueError("Config must include data.csv_path and data.img_root")
    if "training" not in cfg:
        raise ValueError("Config must include training section")
    # add more checks as you like
    LOGGER.debug("Config validation passed.")

# function to load the csv file into a dataframe
def load_csv_to_df(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.shape[0] == 0:
        raise ValueError("CSV contains no rows")
    return df

# function to split the data into train, val, and test sets
def stratified_train_val_test_split(labels: Sequence, val_ratio: float = 0.1, test_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns train_idx, val_idx, test_idx arrays (indices relative to labels sequence)
    Stratified with sklearn StratifiedShuffleSplit.
    """
    labels = np.asarray(labels)
    from sklearn.model_selection import StratifiedShuffleSplit
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=float(test_ratio), random_state=int(seed))
    train_val_idx, test_idx = next(sss1.split(np.zeros(len(labels)), labels))
    if val_ratio <= 0.0:
        train_idx = train_val_idx
        val_idx = np.array([], dtype=int)
    else:
        val_rel = float(val_ratio) / (1.0 - float(test_ratio))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_rel, random_state=int(seed))
        train_rel_idx, val_rel_idx = next(sss2.split(np.zeros(len(train_val_idx)), labels[train_val_idx]))
        train_idx = train_val_idx[train_rel_idx]
        val_idx = train_val_idx[val_rel_idx]
    return np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int), np.asarray(test_idx, dtype=int)

# function to fit the standard scaler on the indices
def fit_standard_scaler_on_indices(df: pd.DataFrame, indices: Sequence[int], exclude_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Fit mean/std on numeric columns using ONLY the rows specified by indices.
    Returns (mean_vector, std_vector, numeric_cols_list)
    """
    exclude_cols = exclude_cols or []
    numeric_cols = [c for c in df.columns if c not in exclude_cols]
    if len(numeric_cols) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32), []
    vals = df.iloc[list(indices)][numeric_cols].to_numpy(dtype=np.float32)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32), numeric_cols

# function to compute the class weights from the labels
def compute_class_weights_from_labels(raw_labels: Sequence, label_to_idx: Dict[Any, int]) -> np.ndarray:
    mapped = [label_to_idx.get(l, 0) for l in raw_labels]
    counts = np.bincount(mapped)
    counts = counts.astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.mean()
    return weights.astype(np.float32)

# function to set the seed for the random number generators
def set_seed(seed: int):
    import torch
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    LOGGER.info("Global seed set to %s", seed)
