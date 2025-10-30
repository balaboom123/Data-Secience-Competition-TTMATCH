import json
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from .constants import CANONICAL_MAP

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
