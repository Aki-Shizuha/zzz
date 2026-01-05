"""
Temporal Transformer Encoder for Landmark-to-Blendshape Transformation
The core "brain" that learns temporal dependencies and facial feature correlations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class TemporalTransformerEncoder(nn.Module):
    """
    Transformer encoder specialized for temporal facial landmark sequences.

    Features:
    - Multi-head self-attention to learn feature correlations
    - Temporal modeling to handle occlusions and smooth predictions
    - Optimized for RTX 4080 (supports large batch sizes)
    - Optional bidirectional processing for offline video analysis

    Args:
        embed_dim: Dimension of input embeddings (e.g., 256)
        num_heads: Number of attention heads (e.g., 8)
        num_layers: Number of transformer layers (4-6 recommended)
        ff_dim: Feedforward network dimension (default: 4 * embed_dim)
        dropout: Dropout rate (default: 0.1)
        bidirectional: Enable bidirectional processing for offline use
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_dim: Optional[int] = None,
        dropout: float = 0.1,
        bidirectional: bool = False
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        if ff_dim is None:
            ff_dim = embed_dim * 4

        # Stack of transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # Layer normalization for output
        self.norm = nn.LayerNorm(embed_dim)

        # Optional reverse pass for bidirectional processing
        if bidirectional:
            self.reverse_layers = nn.ModuleList([
                TransformerEncoderLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                    dropout=dropout
                )
                for _ in range(num_layers)
            ])
            self.reverse_norm = nn.LayerNorm(embed_dim)
            self.fusion = nn.Linear(embed_dim * 2, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the transformer encoder.

        Args:
            x: Input embeddings of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask of shape (seq_len, seq_len)
            return_attention: If True, returns attention weights

        Returns:
            Encoded features of shape (batch, seq_len, embed_dim)
        """
        # Forward pass through transformer layers
        attention_weights = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, mask, return_attention=True)
                attention_weights.append(attn)
            else:
                x = layer(x, mask)

        x = self.norm(x)

        # Bidirectional processing (for offline video)
        if self.bidirectional:
            # Reverse the sequence
            x_rev = torch.flip(x, dims=[1])

            # Process in reverse
            for layer in self.reverse_layers:
                x_rev = layer(x_rev, mask)

            x_rev = self.reverse_norm(x_rev)

            # Flip back and fuse
            x_rev = torch.flip(x_rev, dims=[1])
            x = self.fusion(torch.cat([x, x_rev], dim=-1))

        if return_attention:
            return x, attention_weights
        return x


class TransformerEncoderLayer(nn.Module):
    """
    Single transformer encoder layer with multi-head attention and feedforward network.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embed_dim, ff_dim, dropout)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with residual connections.
        """
        # Multi-head self-attention with residual
        if return_attention:
            attn_out, attn_weights = self.self_attn(x, x, x, mask, return_attention=True)
        else:
            attn_out = self.self_attn(x, x, x, mask)

        x = x + self.dropout1(attn_out)
        x = self.norm1(x)

        # Feedforward with residual
        ff_out = self.feed_forward(x)
        x = x + self.dropout2(ff_out)
        x = self.norm2(x)

        if return_attention:
            return x, attn_weights
        return x


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism.

    This allows the model to learn correlations like:
    - Eye squinting affects cheek blendshapes
    - Mouth opening affects jaw position
    - Temporal dependencies for smooth predictions
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Linear projections for Q, K, V
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Multi-head attention forward pass.

        Args:
            query, key, value: Input tensors of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask
            return_attention: If True, returns attention weights

        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = query.shape

        # Project and split into multiple heads
        qkv = self.qkv_proj(query)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)

        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_out = torch.matmul(attn_weights, v)

        # Concatenate heads and project
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.reshape(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(attn_out)

        if return_attention:
            return output, attn_weights
        return output


class FeedForward(nn.Module):
    """
    Position-wise feedforward network with GELU activation.
    """

    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalTransformerEncoder(TemporalTransformerEncoder):
    """
    Causal (autoregressive) transformer for real-time streaming applications.

    Uses causal masking to ensure predictions only depend on past frames,
    enabling real-time inference.
    """

    def __init__(self, *args, **kwargs):
        # Force bidirectional=False for causal model
        kwargs['bidirectional'] = False
        super().__init__(*args, **kwargs)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal mask to prevent attending to future positions.

        Returns:
            mask: Lower triangular matrix of shape (seq_len, seq_len)
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with causal masking.
        """
        seq_len = x.shape[1]
        causal_mask = self._create_causal_mask(seq_len, x.device)

        if mask is not None:
            causal_mask = causal_mask * mask

        return super().forward(x, causal_mask, return_attention)
