"""Data loading and a reproducible, stratified split.

The public ``Bingsu/Human_Action_Recognition`` dataset ships a "test" split
whose labels are all 0 (unlabelled), so we evaluate only on a held-out part of
the labelled train split: 80% train / 10% validation / 10% test, stratified by
class, with a fixed seed so every number in the README can be reproduced.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

DATASET_ID = "Bingsu/Human_Action_Recognition"
SEED = 42


def load_labelled(dataset_id: str = DATASET_ID):
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split="train")
    return ds, ds.features["labels"].names


def stratified_split(labels: np.ndarray, val: float = 0.1, test: float = 0.1, seed: int = SEED):
    """Return index arrays (train, val, test) with the class balance preserved in each."""
    idx = np.arange(len(labels))
    train_val, test_idx = train_test_split(idx, test_size=test, stratify=labels, random_state=seed)
    train_idx, val_idx = train_test_split(
        train_val, test_size=val / (1 - test), stratify=labels[train_val], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def splits(dataset_id: str = DATASET_ID):
    ds, names = load_labelled(dataset_id)
    tr, va, te = stratified_split(np.array(ds["labels"]))
    return {"train": ds.select(tr), "val": ds.select(va), "test": ds.select(te)}, names
