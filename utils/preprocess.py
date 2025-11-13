import json
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from .constants import (
    CANONICAL_MAP,
    ACTION_ID_TO_GROUP_ID,
    ACTION_GROUP_ID,
    DEFAULT_END_CODE,
    LONG_SHORT_THRESHOLD_POINTID,
)

def canonicalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for canon, alts in CANONICAL_MAP.items():
        for a in alts:
            if a in df.columns:
                rename[a] = canon
                break
    return df.rename(columns=rename)

def to_canonical_name(name: str) -> str:
    """Map any known alias to its canonical column name."""
    if name in CANONICAL_MAP:
        return name
    for canon, alts in CANONICAL_MAP.items():
        if name in alts:
            return canon
    return name  # fallback (already canonical or unknown)

def to_canonical_list(cols: List[str]) -> List[str]:
    """Map a list of names to canonical names (deduplicate while preserving order)."""
    seen = set()
    out = []
    for c in cols:
        cc = to_canonical_name(c)
        if cc not in seen:
            seen.add(cc)
            out.append(cc)
    return out

def build_vocabs(df: pd.DataFrame, categorical_cols: List[str], end_code=-1, zero_code_as_category=True) -> Dict[str, Dict[str, int]]:
    """
    Build vocabulary mappings for categorical columns INCLUDING end_code token.

    Direct mapping: original_id -> token_index
    Token 0 is reserved for PADDING (used in collate_fn for batch padding only).
    All actual category values start from index 1, including end_code (-1).

    Args:
        df: DataFrame with categorical columns
        categorical_cols: List of column names to build vocabs for
        end_code: Special code for end-of-rally marker (e.g., -1), will be included in vocab
        zero_code_as_category: Whether to treat 0 as a valid category

    Returns:
        Dict mapping column_name -> {original_id_str: token_index}
    """
    vocabs: Dict[str, Dict[str, int]] = {}
    for c in categorical_cols:
        if c not in df.columns:
            continue
        vals = df[c].astype("Int64").fillna(end_code).astype(int).to_numpy()
        uniq = np.unique(vals)

        # INCLUDE end_code in vocab (it's semantically meaningful - marks end of rally)
        # Only exclude 0 if specified
        if not zero_code_as_category and 0 in uniq:
            uniq = uniq[uniq != 0]

        # Direct mapping: original_id -> token_index (starting from 1, reserving 0 for PAD)
        tokens = [(str(v), i+1) for i, v in enumerate(sorted(uniq.tolist()))]
        vocabs[c] = {k: v for k, v in tokens}
    return vocabs

def save_vocabs(vocabs: Dict[str, Dict[str, int]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocabs, f, ensure_ascii=False, indent=2)

def load_vocabs(path: str) -> Dict[str, Dict[str, int]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def encode_cats(df: pd.DataFrame, vocabs: Dict[str, Dict[str, int]], end_code=-1) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Encode categorical columns using vocabulary mappings.

    Values not in vocab are mapped to 0 (PAD token - for batch padding only).
    end_code (-1) is now included in vocab and will get its own token index.
    Cardinality includes the PAD token at index 0.

    Args:
        df: DataFrame with categorical columns
        vocabs: Vocabulary mappings from build_vocabs (now includes end_code)
        end_code: Code for end-of-rally marker (now included in vocab)

    Returns:
        Tuple of (encoded_df, cardinalities_dict)
    """
    card = {}
    for c, vocab in vocabs.items():
        if c not in df.columns:
            continue
        # Convert to string and map using vocab
        # NaN values are filled with end_code, which is now in vocab
        # Only truly unknown values (not in training data) will map to 0
        m = df[c].astype("Int64").fillna(end_code).astype(int).astype(str).map(vocab).fillna(0).astype(int)
        df[c] = m
        # Cardinality = max_token_index + 1 (to include PAD at index 0)
        card[c] = max(vocab.values()) + 1
    return df, card


def _safe_int_series(s: pd.Series):
    """Convert series to Int64 handling errors gracefully."""
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _combo_int(a: pd.Series, b: pd.Series, end_code: int):
    """
    Encode pair (a,b) into a single non-negative id; if invalid -> end_code.

    Args:
        a: First series
        b: Second series
        end_code: Value to use for invalid combinations

    Returns:
        Series with combined integer values
    """
    a = _safe_int_series(a)
    b = _safe_int_series(b)
    bad = a.isna() | b.isna() | (a == end_code) | (b == end_code)
    # 100 is safe base given typical small cardinalities
    out = (a.fillna(0).astype(int) * 100 + b.fillna(0).astype(int)).astype(int)
    out[bad] = end_code
    return out


def _action_to_group(s: pd.Series, end_code: int):
    """
    Map action_id to action group (attack/control/defense/serve/unknown).

    Args:
        s: Series of action IDs
        end_code: Value to treat as unknown

    Returns:
        Series with group IDs
    """
    s = _safe_int_series(s)
    out = s.map(lambda x: ACTION_ID_TO_GROUP_ID.get(int(x), ACTION_GROUP_ID["unknown"]) if pd.notna(x) else ACTION_GROUP_ID["unknown"])
    out = out.fillna(ACTION_GROUP_ID["unknown"]).astype(int)
    out[(s == end_code)] = ACTION_GROUP_ID["unknown"]
    return out


def engineer_features(
    df: pd.DataFrame,
    group_key: str,
    time_key: str,
    end_code: int = DEFAULT_END_CODE,
    long_short_threshold: int = LONG_SHORT_THRESHOLD_POINTID,
):
    """
    Engineer new features from existing columns.

    This function creates features that capture temporal patterns, tactical transitions,
    and stroke characteristics for table tennis stroke prediction.

    Features created:
        Categorical: attack_to_defense, is_long, action_group, hand_strength_combo,
                     point_spin_combo, hand_pair, spin_pair
        Numeric: score_diff, delta_point, hand_change, spin_change

    Args:
        df: DataFrame with canonicalized column names
        group_key: Column name for rally grouping (e.g., 'rally_uid')
        time_key: Column name for temporal ordering (e.g., 'stroke_number')
        end_code: Special code for end-of-rally marker (default: -1)
        long_short_threshold: Threshold for classifying point_id as short/long (default: 3)

    Returns:
        Tuple of (df_with_features, new_numeric_cols, new_categorical_cols)
    """
    # Expected base columns (present in both train/test with possible -1 placeholders)
    need_cols = [
        "score_self", "score_opponent", "server_id", "player_self_id",
        "action_id", "point_id", "hand_id", "strength_id", "spin_id"
    ]
    for c in need_cols:
        if c not in df.columns:
            # Create placeholder if truly missing (e.g., labels in test)
            df[c] = end_code

    df = df.sort_values([group_key, time_key]).copy()
    g = df.groupby(group_key, group_keys=False)

    # Previous values (lag features)
    prev_action = g["action_id"].shift(1)
    prev_point = g["point_id"].shift(1)
    prev_hand = g["hand_id"].shift(1)
    prev_strength = g["strength_id"].shift(1)
    prev_spin = g["spin_id"].shift(1)

    # 1) attack_to_defense: Binary indicator of tactical transition
    action_group = _action_to_group(df["action_id"], end_code=end_code)
    prev_action_group = _action_to_group(prev_action, end_code=end_code)
    attack_to_defense = ((prev_action_group == ACTION_GROUP_ID["attack"]) &
                         (action_group == ACTION_GROUP_ID["defense"])).astype(int)


    # 2) score_diff: Score advantage of current player
    score_diff = (df["score_self"].fillna(0).astype(int) -
                  df["score_opponent"].fillna(0).astype(int)).astype(int)

    # 3) is_long: Binary indicator for long/short ball placement
    def _to_long_flag(s: pd.Series):
        s = _safe_int_series(s)
        # Create mask for invalid values
        invalid_mask = s.isna() | (s == end_code) | (s <= 0) | (s > 9)
        # Convert to float to handle NA values properly (NA -> NaN)
        s_float = s.astype(float)
        flag = np.where(
            invalid_mask,
            end_code,
            (s_float > long_short_threshold).astype(int),
        )
        return pd.Series(flag, index=s.index, dtype=int)

    is_long = _to_long_flag(df["point_id"])

    # 4) delta_point: Change in ball placement position
    delta_point = (df["point_id"].fillna(0).astype(int) -
                   prev_point.fillna(0).astype(int)).astype(int)

    # 5) hand_change: Binary indicator of forehand/backhand switch
    # Fill NA before comparison to avoid NA in boolean result
    curr_hand_filled = df["hand_id"].fillna(-999).astype(int)
    prev_hand_filled = prev_hand.fillna(-999).astype(int)
    hand_change = (curr_hand_filled != prev_hand_filled).astype(int)
    hand_change = hand_change.where(prev_hand.notna(), 0)

    # 6) spin_change: Binary indicator of spin type change
    # Fill NA before comparison to avoid NA in boolean result
    curr_spin_filled = df["spin_id"].fillna(-999).astype(int)
    prev_spin_filled = prev_spin.fillna(-999).astype(int)
    spin_change = (curr_spin_filled != prev_spin_filled).astype(int)
    spin_change = spin_change.where(prev_spin.notna(), 0)

    # 7) hand_strength_combo: Combined feature of hand and strength
    hand_strength_combo = _combo_int(df["hand_id"], df["strength_id"], end_code=end_code)

    # 8) point_spin_combo: Combined feature of ball placement and spin
    point_spin_combo = _combo_int(df["point_id"], df["spin_id"], end_code=end_code)

    # Extra pairs (directional transitions)
    hand_pair = _combo_int(prev_hand, df["hand_id"], end_code=end_code)
    spin_pair = _combo_int(prev_spin, df["spin_id"], end_code=end_code)

    # Assemble new features into dataframe
    df["attack_to_defense"] = attack_to_defense.astype(int)
    df["score_diff"] = score_diff.astype(int)
    df["is_long"] = is_long.astype(int)
    df["delta_point"] = delta_point.astype(int)
    df["hand_change"] = hand_change.astype(int)
    df["spin_change"] = spin_change.astype(int)
    df["hand_strength_combo"] = hand_strength_combo.astype(int)
    df["point_spin_combo"] = point_spin_combo.astype(int)
    df["action_group"] = action_group.astype(int)
    df["hand_pair"] = hand_pair.astype(int)
    df["spin_pair"] = spin_pair.astype(int)

    new_cat_cols = [
        "attack_to_defense", "is_long", "action_group", "hand_strength_combo",
        "point_spin_combo", "hand_pair", "spin_pair"
    ]
    new_num_cols = ["score_diff", "delta_point", "hand_change", "spin_change"]

    return df, new_num_cols, new_cat_cols


def build_and_encode_cats(df: pd.DataFrame, cat_cols: list, end_code: int):
    """
    Build vocabulary from categorical columns and encode them in place.

    This function is used during training to create vocabularies from the training data.

    Args:
        df: DataFrame with categorical columns
        cat_cols: List of categorical column names
        end_code: Special code for end-of-rally marker

    Returns:
        Tuple of (encoded_df, cardinalities_dict, vocabs_dict)
    """
    vocabs = {}
    card = {}
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = _safe_int_series(df[c]).fillna(end_code).astype(int)
        uniq = sorted(set(s.tolist() + [end_code]))
        mapping = {int(v): i for i, v in enumerate(uniq)}
        df[c] = s.map(mapping).astype(int)
        vocabs[c] = {str(k): int(v) for k, v in mapping.items()}  # json-friendly
        card[c] = len(mapping)
    return df, card, vocabs
