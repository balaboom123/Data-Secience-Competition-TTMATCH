# models/ftt_multitask.py
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from .ftt_blocks import FTTBackbone, TemporalTransformer, AttentionPoolingCompressor

class MultiTaskFTT(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        d_token: int,
        n_blocks: int,
        n_heads: int,
        attention_dropout: float,
        ffn_hidden_factor: float,
        ffn_dropout: float,
        residual_dropout: float,
        last_layer_query_idx: Optional[List[int]],
        n_classes_action: int,
        n_classes_point: int,
        # Temporal modeling parameters
        use_temporal_model: bool = True,
        n_temporal_blocks: int = 3,
        n_temporal_heads: int = 4,
        temporal_dropout: float = 0.1,
        # Attention pooling parameters
        use_attention_pooling: bool = True,
        attention_pooling_d_out: int = None,
        n_heads_attn_pooling: int = 3
    ):
        super().__init__()
        self.use_temporal_model = use_temporal_model
        self.use_attention_pooling = use_attention_pooling

        ffn_d_hidden = int(d_token * ffn_hidden_factor)

        # Stroke-level FTT encoder (processes individual strokes)
        self.backbone = FTTBackbone(
            n_num_features, cat_cardinalities, d_token,
            n_blocks, n_heads, attention_dropout,
            ffn_d_hidden, ffn_dropout, residual_dropout,
            last_layer_query_idx
        )

        D = self.backbone.d_out

        # Attention pooling compressor (optional)
        if self.use_attention_pooling:
            # Default output dimension: 2*D (CLS + pooled features)
            # Can be customized with attention_pooling_d_out parameter
            self.compressor = AttentionPoolingCompressor(
                d_token=D,
                n_heads=n_heads_attn_pooling,
                d_out=attention_pooling_d_out
            )
            D_compressed = self.compressor.d_out
        else:
            self.compressor = None
            D_compressed = D

        # Temporal transformer (processes sequence of strokes)
        if self.use_temporal_model:
            self.temporal_transformer = TemporalTransformer(
                d_token=D_compressed,
                n_blocks=n_temporal_blocks,
                n_heads=n_temporal_heads,
                dropout=temporal_dropout
            )

        # Multi-task prediction heads
        self.head_action = nn.Linear(D_compressed, n_classes_action)
        self.head_point  = nn.Linear(D_compressed, n_classes_point)
        self.head_server = nn.Linear(D_compressed, 1)

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor],
                attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            x_num: (B, seq_len, n_num_features) - numerical features for each stroke
            x_cat: (B, seq_len, n_cat_features) - categorical features for each stroke
            attention_mask: (B, seq_len) - 1 for valid positions, 0 for padding

        Returns:
            Dict with keys: logits_action, logits_point, logits_server
        """
        if self.use_temporal_model:
            # Process sequences
            B, seq_len = x_num.shape[0], x_num.shape[1] if x_num is not None else x_cat.shape[1]

            # Process each stroke through FTT backbone
            stroke_embeddings = []
            for t in range(seq_len):
                x_num_t = x_num[:, t, :] if x_num is not None else None  # (B, n_num_features)
                x_cat_t = x_cat[:, t, :] if x_cat is not None else None  # (B, n_cat_features)

                if self.use_attention_pooling:
                    # Use attention pooling to compress feature tokens
                    x_tokens_t, x_cls_t = self.backbone(x_num_t, x_cat_t, return_all=True)
                    h_t = self.compressor(x_tokens_t, x_cls_t)  # (B, d_compressed)
                else:
                    # Use only CLS token
                    h_t = self.backbone(x_num_t, x_cat_t)  # (B, d_token)

                stroke_embeddings.append(h_t)

            # Stack stroke embeddings
            stroke_embeddings = torch.stack(stroke_embeddings, dim=1)  # (B, seq_len, d_compressed)

            # Apply temporal transformer
            h = self.temporal_transformer(stroke_embeddings, attention_mask)  # (B, d_compressed)
        else:
            # Legacy mode: single stroke (for backward compatibility)
            if self.use_attention_pooling:
                x_tokens, x_cls = self.backbone(x_num, x_cat, return_all=True)
                h = self.compressor(x_tokens, x_cls)
            else:
                h = self.backbone(x_num, x_cat)

        # Multi-task prediction
        return {
            "logits_action": self.head_action(h),
            "logits_point":  self.head_point(h),
            "logits_server": self.head_server(h).squeeze(-1),  # (B,)
        }
