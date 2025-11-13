from typing import Dict, List, Optional, Tuple
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import random

class TTDataset(Dataset):
    """(Unused by sequence pipeline; kept for completeness)."""
    def __init__(self, df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str],
                 y_cols: Dict[str, str], scaler: Optional[Dict[str, Tuple[float,float]]] = None):
        self.df = df.reset_index(drop=True)
        self.numeric_cols = [c for c in numeric_cols if c in df.columns]
        self.categorical_cols = [c for c in categorical_cols if c in df.columns]
        self.ycols = y_cols
        self.scaler = scaler or self._fit_scaler()
        for c in self.numeric_cols:
            mu, std = self.scaler[c]
            self.df[c] = (self.df[c].astype(float) - mu) / (std + 1e-9)

    def _fit_scaler(self):
        S = {}
        for c in self.numeric_cols:
            x = self.df[c].astype(float).to_numpy()
            S[c] = (float(np.nanmean(x)), float(np.nanstd(x)))
        return S

    def save_scaler(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)

    @staticmethod
    def load_scaler(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x_num = torch.tensor(row[self.numeric_cols].to_numpy(dtype=float), dtype=torch.float32) if self.numeric_cols else None
        x_cat = torch.tensor(row[self.categorical_cols].to_numpy(dtype=int), dtype=torch.long) if self.categorical_cols else None
        y = {
            "y_action": torch.tensor(int(row[self.ycols["action"]])),
            "y_point":  torch.tensor(int(row[self.ycols["point"]])),
            "y_server": torch.tensor(int(row[self.ycols["server"]])),
            "rally_uid": torch.tensor(int(row["rally_uid"])) if "rally_uid" in self.df.columns else torch.tensor(0),
        }
        return x_num, x_cat, y


def prepare_data(
    df: pd.DataFrame,
    group_key: str,
    time_key: str,
    label_cols: list,
    end_code: int = -1,
    base_num_cols: list = None,
    base_cat_cols: list = None,
    add_engineered: bool = True,
    return_feature_lists: bool = False,
):
    """
    Sort by (group, time). Drop rows whose LABEL columns equal end_code.
    Optionally engineer new features and return expanded feature lists.

    Args:
        df: Input DataFrame
        group_key: Column for grouping (e.g., 'rally_uid')
        time_key: Column for temporal ordering (e.g., 'stroke_number')
        label_cols: List of label columns to filter by end_code
        end_code: Special code for end-of-rally marker (default: -1)
        base_num_cols: Base numeric columns (for feature engineering)
        base_cat_cols: Base categorical columns (for feature engineering)
        add_engineered: Whether to add engineered features (default: True)
        return_feature_lists: Whether to return expanded feature lists (default: False)

    Returns:
        If return_feature_lists=True: (df, num_cols, cat_cols)
        Otherwise: df
    """
    from .preprocess import engineer_features

    # Sort by (group, time) first
    df = df.sort_values([group_key, time_key]).copy()

    # Engineer features BEFORE filtering (to capture all temporal patterns)
    if add_engineered:
        df, new_num_cols, new_cat_cols = engineer_features(
            df, group_key=group_key, time_key=time_key, end_code=end_code
        )
    else:
        new_num_cols, new_cat_cols = [], []

    # Filter rows where LABEL columns equal end_code
    # Note: we only filter on label columns; -1 in other feature columns is allowed
    for col in label_cols:
        if col in df.columns:
            df = df[df[col] != end_code].copy()
    df = df.reset_index(drop=True)

    if return_feature_lists:
        num_cols = (base_num_cols or []) + new_num_cols
        cat_cols = (base_cat_cols or []) + new_cat_cols

        # De-duplicate while preserving order
        def _uniq(xs):
            seen = set()
            out = []
            for x in xs:
                if x not in seen:
                    out.append(x)
                    seen.add(x)
            return out

        num_cols = _uniq(num_cols)
        cat_cols = _uniq(cat_cols)
        return df, num_cols, cat_cols

    return df


class TTSequenceDataset(Dataset):
    """
    Sequence dataset for next-stroke prediction.

    Training:
      - For a rally with n strokes, we create samples for targets i in [1..n-1].
      - Input indices cover strokes [start .. i-1] (EXCLUSIVE of target).
      - Thus the model sees 1..(i-1) to predict i.

    Inference:
      - For a rally with k strokes, we create ONE sample.
      - Input indices cover strokes [start .. k] (i.e., all k strokes).
      - We then predict the (k+1)-th stroke. Targets are dummy, but rally_uid is carried.

    Padding/Truncation:
      - If input length < max_stroke -> collate() pads with zeros (num=0.0, cat=0).
      - If input length > max_stroke -> keep the most recent 'max_stroke' strokes.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str],
        categorical_cols: List[str],
        y_cols: Dict[str, str],
        group_key: str,
        time_key: str,
        max_stroke: int = 16,
        min_stroke: int = 1,
        use_variable_length: bool = True,
        is_training: bool = True,
        is_inference: bool = False,
        scaler: Optional[Dict[str, Tuple[float,float]]] = None,
    ):
        assert group_key in df.columns and time_key in df.columns, "group_key/time_key must exist in df"
        self.df = df.sort_values([group_key, time_key]).reset_index(drop=True)
        self.numeric_cols = [c for c in numeric_cols if c in df.columns]
        self.categorical_cols = [c for c in categorical_cols if c in df.columns]
        self.ycols = y_cols
        self.group_key = group_key
        self.time_key = time_key
        self.max_stroke = int(max_stroke)
        self.min_stroke = int(min_stroke)
        self.use_variable_length = (use_variable_length and is_training)
        self.is_training = is_training
        self.is_inference = is_inference
        # Fit/apply standardization to NUM only
        self.scaler = scaler or self._fit_scaler()
        for c in self.numeric_cols:
            mu, std = self.scaler[c]
            self.df[c] = (self.df[c].astype(float) - mu) / (std + 1e-9)
        # build per-rally index
        self._build_index()

    def _fit_scaler(self):
        S = {}
        for c in self.numeric_cols:
            x = self.df[c].astype(float).to_numpy()
            S[c] = (float(np.nanmean(x)), float(np.nanstd(x)))
        return S

    def save_scaler(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)

    @staticmethod
    def load_scaler(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)

    def _build_index(self):
        """
        Build a list of samples:
          Training: (rally_indices, target_pos) with target_pos in [1..n-1].
          Inference: (rally_indices, None) one per rally (predict next after last).
        """
        self.samples: List[Tuple[List[int], Optional[int]]] = []
        for _, group_df in self.df.groupby(self.group_key, sort=False):
            indices = group_df.index.tolist()
            n = len(indices)
            if self.is_inference:
                # Always create one sample even if n==1
                self.samples.append((indices, None))
            else:
                # Need at least 2 strokes to predict the 2nd from the 1st
                if n <= 1:
                    continue
                for target_pos in range(1, n):
                    self.samples.append((indices, target_pos))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rally_indices, target_pos = self.samples[idx]

        if self.is_inference:
            # Use all available strokes as input to predict the next one
            n = len(rally_indices)
            available_input = n  # we can feed all n strokes
            window_size = min(self.max_stroke, available_input)
            start_pos = n - window_size
            input_indices = rally_indices[start_pos:n]  # [start .. n-1], inclusive of last observed stroke
            # Build X
            input_rows = self.df.iloc[input_indices].copy()
            x_num = torch.tensor(input_rows[self.numeric_cols].to_numpy(dtype=float), dtype=torch.float32) if self.numeric_cols else None
            x_cat = torch.tensor(input_rows[self.categorical_cols].to_numpy(dtype=int), dtype=torch.long) if self.categorical_cols else None
            attention_mask = torch.ones(len(input_indices), dtype=torch.long)
            # Dummy targets, but keep rally_uid for submission
            rally_uid_val = int(self.df.iloc[rally_indices[0]][self.group_key])
            y = {
                "y_action": torch.tensor(0, dtype=torch.long),
                "y_point":  torch.tensor(0, dtype=torch.long),
                "y_server": torch.tensor(0, dtype=torch.long),
                "rally_uid": torch.tensor(rally_uid_val, dtype=torch.long),
            }
            return x_num, x_cat, attention_mask, y

        # ===== Training case =====
        # Input is up to (but EXCLUDING) target position.
        available_input = target_pos  # positions [0 .. target_pos-1]
        # Choose window length
        if self.use_variable_length:
            lo = max(1, self.min_stroke)               # at least one frame
            hi = min(self.max_stroke, available_input)  # cannot exceed available
            window_size = hi if hi <= lo else random.randint(lo, hi)
        else:
            window_size = min(self.max_stroke, available_input)
        start_pos = max(0, available_input - window_size)
        input_indices = rally_indices[start_pos:target_pos]  # EXCLUSIVE of target
        # Sanity: ensure we have at least one input frame
        if len(input_indices) == 0:
            # fallback: if target_pos==0 (shouldn't happen), push one frame
            input_indices = [rally_indices[0]]

        # Build X
        input_rows = self.df.iloc[input_indices].copy()
        x_num = torch.tensor(input_rows[self.numeric_cols].to_numpy(dtype=float), dtype=torch.float32) if self.numeric_cols else None
        x_cat = torch.tensor(input_rows[self.categorical_cols].to_numpy(dtype=int), dtype=torch.long) if self.categorical_cols else None
        attention_mask = torch.ones(len(input_indices), dtype=torch.long)

        # Build y from the TRUE target row (= current stroke i)
        target_row = self.df.iloc[rally_indices[target_pos]]
        y = {
            "y_action": torch.tensor(int(target_row[self.ycols["action"]]), dtype=torch.long),
            "y_point":  torch.tensor(int(target_row[self.ycols["point"]]),  dtype=torch.long),
            "y_server": torch.tensor(int(target_row[self.ycols["server"]]), dtype=torch.long),
            "rally_uid": torch.tensor(int(target_row[self.group_key]), dtype=torch.long),
        }
        return x_num, x_cat, attention_mask, y


def collate_sequence_batch(batch):
    """
    Pad to the longest sequence in the batch.

    Padding strategy:
      - Numeric features: padded with 0.0
      - Categorical features: padded with 0 (PAD token, reserved in vocabulary)
      - Attention mask: 0 for padding positions, 1 for valid positions

    Note: Token index 0 is reserved for padding across all categorical features.
          All actual category values use indices >= 1.
    """
    x_nums, x_cats, masks, ys = zip(*batch)
    B = len(batch)
    max_L = max(m.size(0) for m in masks)

    # Pad numeric features with 0.0
    if x_nums[0] is not None:
        n_num = x_nums[0].size(1)
        x_num_padded = torch.zeros(B, max_L, n_num, dtype=torch.float32)
        for i, x in enumerate(x_nums):
            L = x.size(0)
            x_num_padded[i, :L, :] = x
    else:
        x_num_padded = None

    # Pad categorical features with 0 (PAD token)
    if x_cats[0] is not None:
        n_cat = x_cats[0].size(1)
        x_cat_padded = torch.zeros(B, max_L, n_cat, dtype=torch.long)
        for i, x in enumerate(x_cats):
            L = x.size(0)
            x_cat_padded[i, :L, :] = x
    else:
        x_cat_padded = None

    # Pad attention mask (0=padding, 1=valid)
    attn_padded = torch.zeros(B, max_L, dtype=torch.long)
    for i, m in enumerate(masks):
        L = m.size(0)
        attn_padded[i, :L] = m

    # Stack y
    y_batch = {
        "y_action": torch.stack([y["y_action"] for y in ys]),
        "y_point":  torch.stack([y["y_point"]  for y in ys]),
        "y_server": torch.stack([y["y_server"] for y in ys]),
        "rally_uid": torch.stack([y["rally_uid"] for y in ys]),
    }
    return x_num_padded, x_cat_padded, attn_padded, y_batch
