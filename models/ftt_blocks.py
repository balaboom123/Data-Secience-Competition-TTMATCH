# models/ftt_blocks.py
import math
import time
import warnings
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ModuleType = Union[str, nn.Module]

def _make(module: ModuleType, *args, **kwargs):
    if isinstance(module, str):
        if module == "ReGLU":
            return ReGLU()
        if module == "GEGLU":
            return GEGLU()
        if module == "Identity":
            return nn.Identity()
        # nn.Xxx
        return getattr(nn, module)(*args, **kwargs)
    return module

def _glu_size(act: ModuleType) -> int:
    if isinstance(act, str) and act.endswith("GLU"):
        return 2
    if isinstance(act, nn.Module) and act.__class__.__name__.endswith("GLU"):
        return 2
    return 1

class ReGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.relu(a) * b

class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return F.gelu(a) * b

# --------- Feature Tokenizers ---------
class NumericalFeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_token: int, bias=True, init="uniform"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token)) if bias else None
        self._init(self.weight, d_token, init)
        if self.bias is not None:
            self._init(self.bias, d_token, init)

    @staticmethod
    def _init(w: torch.Tensor, d: int, init: str):
        s = 1 / math.sqrt(d)
        if init == "uniform":
            nn.init.uniform_(w, -s, s)
        else:
            nn.init.normal_(w, std=s)

    @property
    def n_tokens(self): return self.weight.shape[0]
    @property
    def d_token(self): return self.weight.shape[1]

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # (B, F) -> (B, F, D)
        x = self.weight[None] * x_num[..., None]
        if self.bias is not None:
            x = x + self.bias[None]
        return x

class CategoricalFeatureTokenizer(nn.Module):
    def __init__(self, cardinalities: List[int], d_token: int, bias=True, init="uniform"):
        super().__init__()
        assert len(cardinalities) > 0
        self.cardinalities = cardinalities
        self.emb = nn.Embedding(sum(cardinalities), d_token)
        self.bias = nn.Parameter(torch.empty(len(cardinalities), d_token)) if bias else None

        s = 1 / math.sqrt(d_token)
        if init == "uniform":
            nn.init.uniform_(self.emb.weight, -s, s)
        else:
            nn.init.normal_(self.emb.weight, std=s)
        if self.bias is not None:
            if init == "uniform":
                nn.init.uniform_(self.bias, -s, s)
            else:
                nn.init.normal_(self.bias, std=s)

        # prefix sums for offsets
        offs = [0]
        for c in cardinalities[:-1]:
            offs.append(offs[-1] + c)
        self.register_buffer("offsets", torch.tensor(offs, dtype=torch.long), persistent=False)

    @property
    def n_tokens(self): return len(self.cardinalities)
    @property
    def d_token(self): return self.emb.embedding_dim

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.emb(x_cat + self.offsets[None])
        if self.bias is not None:
            x = x + self.bias[None]
        return x

class FeatureTokenizer(nn.Module):
    def __init__(self, n_num_features: int, cat_cardinalities: List[int], d_token: int):
        super().__init__()
        self.num_tok = NumericalFeatureTokenizer(n_num_features, d_token, True, "uniform") if n_num_features > 0 else None
        self.cat_tok = CategoricalFeatureTokenizer(cat_cardinalities, d_token, True, "uniform") if len(cat_cardinalities) > 0 else None
        self.initialization = "uniform"

    @property
    def d_token(self):
        return (self.num_tok.d_token if self.num_tok is not None else self.cat_tok.d_token)

    @property
    def n_tokens(self):
        return (self.num_tok.n_tokens if self.num_tok else 0) + (self.cat_tok.n_tokens if self.cat_tok else 0)

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor]) -> torch.Tensor:
        outs = []
        if self.num_tok is not None:
            outs.append(self.num_tok(x_num))
        if self.cat_tok is not None:
            outs.append(self.cat_tok(x_cat))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

class CLSToken(nn.Module):
    def __init__(self, d_token: int, init="uniform"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_token))
        s = 1 / math.sqrt(d_token)
        if init == "uniform":
            nn.init.uniform_(self.weight, -s, s)
        else:
            nn.init.normal_(self.weight, std=s)

    def expand(self, batch: int) -> torch.Tensor:
        return self.weight.view(1, 1, -1).expand(batch, 1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.expand(x.size(0))], dim=1)

# --------- Attention & Transformer ---------
class MultiheadAttention(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float, bias=True, init="kaiming"):
        super().__init__()
        assert d_token % n_heads == 0
        self.n_heads = n_heads
        self.Wq = nn.Linear(d_token, d_token, bias=bias)
        self.Wk = nn.Linear(d_token, d_token, bias=bias)
        self.Wv = nn.Linear(d_token, d_token, bias=bias)
        self.Wo = nn.Linear(d_token, d_token, bias=bias) if n_heads > 1 else None
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        if init == "xavier":
            nn.init.xavier_uniform_(self.Wq.weight, gain=1 / math.sqrt(2))
            nn.init.xavier_uniform_(self.Wk.weight, gain=1 / math.sqrt(2))
            nn.init.xavier_uniform_(self.Wv.weight, gain=1 / math.sqrt(2))
            if self.Wo is not None:
                nn.init.zeros_(self.Wo.bias)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.n_heads
        d = D // H
        return x.view(B, T, H, d).transpose(1, 2).reshape(B * H, T, d)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        Q = self._reshape(self.Wq(q))
        K = self._reshape(self.Wk(kv))
        V = self._reshape(self.Wv(kv))
        attn_logits = Q @ K.transpose(1, 2) / math.sqrt(K.shape[-1])
        attn = F.softmax(attn_logits, dim=-1)
        if self.drop: attn = self.drop(attn)
        x = attn @ V
        B, Tq, D = q.shape
        H = self.n_heads
        d = D // H
        x = x.view(B, H, Tq, d).transpose(1, 2).reshape(B, Tq, D)
        if self.Wo is not None:
            x = self.Wo(x)
        return x, {"attention_probs": attn, "attention_logits": attn_logits}

class TransformerEncoder(nn.Module):
    WARN_PRN = {"first_prenorm": True, "prenorm": True}

    class FFN(nn.Module):
        def __init__(self, d_token: int, d_hidden: int, dropout: float, activation: ModuleType):
            super().__init__()
            k = _glu_size(activation)
            self.fc1 = nn.Linear(d_token, d_hidden * k, bias=True)
            self.act = _make(activation)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(d_hidden, d_token, bias=True)
        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            return x

    def __init__(
        self,
        d_token: int,
        n_blocks: int,
        n_heads: int,
        attention_dropout: float,
        ffn_d_hidden: int,
        ffn_dropout: float,
        residual_dropout: float,
        prenormalization: bool = True,
        first_prenormalization: bool = False,
        attention_norm: str = "LayerNorm",
        ffn_norm: str = "LayerNorm",
        last_layer_query_idx: Optional[List[int]] = None,
    ):
        super().__init__()
        if not prenormalization and first_prenormalization:
            raise ValueError("If prenormalization=False then first_prenormalization must be False")

        self.blocks = nn.ModuleList([])
        for i in range(n_blocks):
            blk = nn.ModuleDict({
                "attn": MultiheadAttention(d_token, n_heads, attention_dropout, bias=True, init="kaiming"),
                "ffn": TransformerEncoder.FFN(d_token, ffn_d_hidden, ffn_dropout, "ReGLU"),
                "attn_drop": nn.Dropout(residual_dropout),
                "ffn_drop": nn.Dropout(residual_dropout),
                "out": nn.Identity(),
            })
            if i or not prenormalization or first_prenormalization:
                blk["attn_norm"] = _make(attention_norm, d_token)
            blk["ffn_norm"] = _make(ffn_norm, d_token)
            self.blocks.append(blk)

        self.prenorm = prenormalization
        self.last_query = last_layer_query_idx

    def _start(self, layer, kind, x):
        x_res = x
        if self.prenorm:
            key = f"{kind}_norm"
            if key in layer:
                x_res = layer[key](x_res)
        return x_res

    def _end(self, layer, kind, x, x_res):
        x_res = layer[f"{kind}_drop"](x_res)
        x = x + x_res
        if not self.prenorm:
            x = layer[f"{kind}_norm"](x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        for li, layer in enumerate(self.blocks):
            q_idx = self.last_query if (li + 1 == len(self.blocks) and self.last_query is not None) else None
            x_res = self._start(layer, "attn", x)
            q = x_res if q_idx is None else x_res[:, q_idx]
            x_res, _ = layer["attn"](q, x_res)
            if q_idx is not None:
                x = x[:, q_idx]
            x = self._end(layer, "attn", x, x_res)

            x_res = self._start(layer, "ffn", x)
            x_res = layer["ffn"](x_res)
            x = self._end(layer, "ffn", x, x_res)
            x = layer["out"](x)
        return x

class FTTBackbone(nn.Module):
    """Tokenizer + CLS + Encoder, returns CLS representation (without task heads)"""
    def __init__(self, n_num_features: int, cat_cardinalities: List[int], d_token: int,
                 n_blocks: int, n_heads: int, attention_dropout: float,
                 ffn_d_hidden: int, ffn_dropout: float, residual_dropout: float,
                 last_layer_query_idx: Optional[List[int]] = None):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num_features, cat_cardinalities, d_token)
        self.cls = CLSToken(self.tokenizer.d_token, "uniform")
        self.encoder = TransformerEncoder(
            d_token=d_token, n_blocks=n_blocks, n_heads=n_heads,
            attention_dropout=attention_dropout, ffn_d_hidden=ffn_d_hidden,
            ffn_dropout=ffn_dropout, residual_dropout=residual_dropout,
            prenormalization=True, first_prenormalization=False,
            attention_norm="LayerNorm", ffn_norm="LayerNorm",
            last_layer_query_idx=last_layer_query_idx,
        )
        self.norm = nn.LayerNorm(d_token)
        self.act = nn.ReLU()

    @property
    def d_out(self): return self.tokenizer.d_token

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor],
                return_all: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x_num: Numerical features (B, n_num_features)
            x_cat: Categorical features (B, n_cat_features)
            return_all: If True, return (feature_tokens, cls_token) for attention pooling

        Returns:
            If return_all=False: (B, D) - CLS representation
            If return_all=True: ((B, F, D), (B, D)) - (feature tokens, CLS token)
        """
        x = self.tokenizer(x_num, x_cat)     # (B, F, D)
        x = self.cls(x)                      # (B, F+1, D)
        x = self.encoder(x)                  # (B, Q, D) where Q=F+1 or len(last_query)

        if return_all:
            # Return separate feature tokens and CLS token
            x_tokens = x[:, :-1]             # (B, F, D) - feature tokens
            x_cls = x[:, -1]                 # (B, D) - CLS token
            x_cls = self.norm(x_cls)
            x_cls = self.act(x_cls)
            return x_tokens, x_cls
        else:
            # Original behavior: return only CLS
            x = x[:, -1]                     # Extract CLS
            x = self.norm(x)
            x = self.act(x)
            return x                         # (B, D)


class AttentionPoolingCompressor(nn.Module):
    """
    Attention pooling layer that compresses N feature tokens into a single vector
    using learnable attention weights, then concatenates with CLS token for richer representation.

    This allows the model to automatically learn which feature tokens are important,
    rather than relying solely on the CLS token or naive averaging.
    """
    def __init__(self, d_token: int, d_out: int = None):
        """
        Args:
            d_token: Dimension of each token
            d_out: Output dimension (default: 2 * d_token for [CLS + pooled features])
        """
        super().__init__()
        self.attn_proj = nn.Linear(d_token, 1)  # Learnable attention projection
        self.d_out = d_out or (2 * d_token)     # Default output = 2D (CLS + pooled)
        self.proj = nn.Linear(2 * d_token, self.d_out)

    def forward(self, x_attr: torch.Tensor, x_cls: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_attr: (B, N, D) - feature token embeddings (excluding CLS)
            x_cls:  (B, D)    - CLS token embedding

        Returns:
            x_out:  (B, d_out) - compressed representation
        """
        # 1. Compute attention weights over tokens (softmax normalization)
        attn_weights = torch.softmax(self.attn_proj(x_attr), dim=1)  # (B, N, 1)

        # 2. Weighted average of feature tokens
        x_attr_pool = torch.sum(attn_weights * x_attr, dim=1)        # (B, D)

        # 3. Concatenate CLS token with pooled features
        x_concat = torch.cat([x_cls, x_attr_pool], dim=-1)           # (B, 2D)

        # 4. Optional projection to control output dimension
        x_out = self.proj(x_concat)                                  # (B, d_out)
        return x_out


class TemporalTransformer(nn.Module):
    """
    Temporal transformer for processing sequences of stroke embeddings.

    Takes a sequence of stroke embeddings (each from FTT) and models
    temporal dependencies across strokes using self-attention.
    """
    def __init__(self, d_token: int, n_blocks: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_token = d_token
        self.n_blocks = n_blocks
        self.n_heads = n_heads

        # Positional encoding for temporal position
        self.pos_encoding = nn.Parameter(torch.randn(1, 512, d_token) * 0.02)  # Max 512 strokes

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)

        # Output normalization
        self.norm = nn.LayerNorm(d_token)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, d_token) - sequence of stroke embeddings
            attention_mask: (B, seq_len) - 1 for valid positions, 0 for padding

        Returns:
            out: (B, d_token) - final representation (last non-padded position)
        """
        B, seq_len, d = x.shape

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]

        # Create attention mask for transformer (convert to bool, True = ignore)
        if attention_mask is not None:
            # PyTorch transformer expects: False = attend, True = ignore
            src_key_padding_mask = (attention_mask == 0)  # (B, seq_len)
        else:
            src_key_padding_mask = None

        # Apply transformer
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # (B, seq_len, d_token)

        # Extract representation from last valid position
        if attention_mask is not None:
            # Find last non-padded position for each sample
            seq_lengths = attention_mask.sum(dim=1)  # (B,)
            last_indices = seq_lengths - 1  # (B,)
            # Gather last valid position
            out = x[torch.arange(B, device=x.device), last_indices]  # (B, d_token)
        else:
            out = x[:, -1]  # (B, d_token)

        out = self.norm(out)
        return out
