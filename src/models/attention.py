"""
Position-aware self-attention for SIEVE.

This module implements position-aware dense self-attention over the sparse
variant set: attention runs over the variant-present positions of a sample
(not all genomic positions) while preserving spatial relationships through
relative position bias.

Key features:
- Multi-head attention over the observed variant positions
- Relative position bias with logarithmic bucketing
- Proper masking for variable-length sequences
- Numerically stable implementation

Author: Francesco Lescai
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.encoding import relative_position_bucket


# Number of variant pairs whose one-hot rows are materialised at once in the
# backward pass of the bucket-bias lookup. 2**20 pairs keep the temporary
# one-hot block near 140 MB for 33 buckets; larger chunks were not faster.
_BUCKET_GRAD_CHUNK = 1 << 20


class _BucketBiasLookup(torch.autograd.Function):
    """
    Bias-table lookup ``weight[buckets]`` with a deterministic, fast backward.

    The forward pass is the same gather as ``nn.Embedding``. The gradient of
    the table is the per-bucket sum of the incoming gradient. ``nn.Embedding``
    computes that sum with a sort-based segmented reduction that slows down
    sharply when one index dominates, as the cross-chromosome bucket does in
    chromosome-aware attention; atomic per-bucket accumulation is fast but
    run-to-run non-deterministic. Here each chunk of pairs is one-hot encoded
    and reduced with a matrix product, and chunks are added in a fixed order,
    so repeated runs on the same GPU give bit-identical gradients.
    """

    @staticmethod
    def forward(ctx, weight: Tensor, buckets: Tensor) -> Tensor:
        ctx.save_for_backward(buckets)
        ctx.num_rows = weight.shape[0]
        return weight[buckets]

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (buckets,) = ctx.saved_tensors
        flat_buckets = buckets.reshape(-1)
        flat_grad = grad_output.reshape(-1, grad_output.shape[-1])
        grad_weight = flat_grad.new_zeros(ctx.num_rows, flat_grad.shape[1])
        for start in range(0, flat_buckets.numel(), _BUCKET_GRAD_CHUNK):
            chunk = flat_buckets[start:start + _BUCKET_GRAD_CHUNK]
            # scatter_ writes (does not accumulate) one 1 per row, so building
            # the one-hot block is itself deterministic.
            one_hot = flat_grad.new_zeros(chunk.numel(), ctx.num_rows)
            one_hot.scatter_(1, chunk.unsqueeze(1), 1.0)
            grad_weight += one_hot.T @ flat_grad[start:start + _BUCKET_GRAD_CHUNK]
        return grad_weight, None


class PositionAwareSparseAttention(nn.Module):
    """
    Position-aware self-attention over variant positions.

    The name is retained from an earlier design and is kept stable for
    compatibility. Attention here is dense over the set of variants a sample
    carries; the sparsity is a property of the input representation, which
    materialises only alternate-allele sites, not of the attention pattern.
    Cost is therefore quadratic in the number of variants per sample rather
    than in the number of genomic positions.

    Unlike DeepRVAT (which uses permutation-invariant deep sets), this
    attention mechanism preserves genomic position information through a
    learnable relative position bias.

    The attention computation includes:
    1. Standard multi-head attention (Q, K, V)
    2. Relative position bias based on genomic distance
    3. Proper masking for padding and invalid positions

    Attention formula:
        attention = softmax((Q @ K.T) / sqrt(d_k) + position_bias) @ V

    Parameters
    ----------
    latent_dim : int
        Dimension of input embeddings
    num_heads : int
        Number of attention heads (default: 4)
    dropout : float
        Dropout probability (default: 0.1)
    num_position_buckets : int
        Number of relative position buckets (default: 32)
    max_distance : int
        Maximum genomic distance to consider (default: 100,000 bp)
    num_chromosomes : int
        Number of chromosomes for the chromosome embedding (default: 0, none).
    chromosome_aware : bool
        When True (default), the position bias has a dedicated cross-chromosome
        row and ``chrom_ids`` select it and the chromosome embedding. When
        False, the layer is the chromosome-blind attention of checkpoints
        trained before the chromosome-aware position bias: ``num_buckets`` bias
        rows, no chromosome embedding, and ``chrom_ids`` ignored, so every pair
        is bucketed by absolute coordinate difference.

    Attributes
    ----------
    query : nn.Linear
        Query projection
    key : nn.Linear
        Key projection
    value : nn.Linear
        Value projection
    position_bias : nn.Embedding
        Learnable position bias for each bucket and head
    output_proj : nn.Linear
        Output projection

    Examples
    --------
    >>> attention = PositionAwareSparseAttention(latent_dim=64, num_heads=4)
    >>> x = torch.randn(2, 10, 64)  # [batch, variants, latent_dim]
    >>> positions = torch.tensor([[100, 200, 300, ...], [...]])  # [batch, variants]
    >>> mask = torch.ones(2, 10, dtype=torch.bool)  # [batch, variants]
    >>> output, attn_weights = attention(x, positions, mask)
    >>> output.shape
    torch.Size([2, 10, 64])
    >>> attn_weights.shape
    torch.Size([2, 4, 10, 10])  # [batch, heads, queries, keys]
    """

    def __init__(
        self,
        latent_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_position_buckets: int = 32,
        max_distance: int = 100000,
        num_chromosomes: int = 0,
        chromosome_aware: bool = True,
    ):
        super().__init__()

        assert latent_dim % num_heads == 0, "latent_dim must be divisible by num_heads"

        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.num_position_buckets = num_position_buckets
        self.max_distance = max_distance
        self.chromosome_aware = chromosome_aware
        self.num_chromosomes = num_chromosomes if chromosome_aware else 0

        # Attention projections
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(latent_dim, latent_dim)
        self.value = nn.Linear(latent_dim, latent_dim)

        # Learnable position bias.
        # Chromosome-aware shape: (num_position_buckets + 1, num_heads). The
        # extra row holds the single learned cross-chromosome bias used when
        # chrom_ids are passed through forward(). The chromosome-blind layer
        # keeps the original (num_position_buckets, num_heads) shape so that
        # earlier checkpoints load strictly.
        num_bias_rows = num_position_buckets + 1 if chromosome_aware else num_position_buckets
        self.position_bias = nn.Embedding(num_bias_rows, num_heads)

        # Optional chromosome embedding added to inputs before computing Q/K/V.
        # Disambiguates variants that share a coordinate on different
        # chromosomes. Allocated only when num_chromosomes > 0; one extra row
        # covers padding sentinel values that may be passed during forward().
        if self.num_chromosomes > 0:
            self.chrom_embedding = nn.Embedding(self.num_chromosomes + 1, latent_dim)
            nn.init.zeros_(self.chrom_embedding.weight)
        else:
            self.chrom_embedding = None

        # Output projection
        self.output_proj = nn.Linear(latent_dim, latent_dim)

        self.dropout = nn.Dropout(dropout)

        # Initialize position bias to zero (no bias initially)
        nn.init.zeros_(self.position_bias.weight)

    def _compute_position_bias(
        self,
        query_positions: Tensor,
        key_positions: Tensor,
        query_chroms: Optional[Tensor] = None,
        key_chroms: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute relative position bias.

        Parameters
        ----------
        query_positions : Tensor
            Query positions, shape (batch, num_queries)
        key_positions : Tensor
            Key positions, shape (batch, num_keys)
        query_chroms : Optional[Tensor]
            Query chromosome ids, shape (batch, num_queries). When provided,
            cross-chromosome pairs are routed to the dedicated bucket.
        key_chroms : Optional[Tensor]
            Key chromosome ids, shape (batch, num_keys).

        Returns
        -------
        Tensor
            Position bias, shape (batch, num_heads, num_queries, num_keys)
        """
        batch_size = query_positions.shape[0]

        # Compute relative position buckets for each batch element
        # We need to process each sample in the batch separately
        position_buckets_list = []
        for b in range(batch_size):
            # Get positions for this batch element
            query_pos_b = query_positions[b]  # (num_queries,)
            key_pos_b = key_positions[b]      # (num_keys,)

            q_chrom_b = query_chroms[b] if query_chroms is not None else None
            k_chrom_b = key_chroms[b] if key_chroms is not None else None

            # Compute buckets for this sample
            buckets_b = relative_position_bucket(
                query_pos_b,
                key_pos_b,
                num_buckets=self.num_position_buckets,
                max_distance=self.max_distance,
                query_chroms=q_chrom_b,
                key_chroms=k_chrom_b,
            )  # (num_queries, num_keys)

            position_buckets_list.append(buckets_b)

        # Stack to get (batch, num_queries, num_keys)
        position_buckets = torch.stack(position_buckets_list, dim=0)

        # Get learnable bias for each bucket
        # position_bias.weight: (num_position_buckets + 1, num_heads)
        # position_buckets: (batch, num_queries, num_keys)
        # Result: (batch, num_queries, num_keys, num_heads)
        # Same values as self.position_bias(position_buckets); the custom
        # lookup only replaces how the table gradient is summed.
        bias = _BucketBiasLookup.apply(self.position_bias.weight, position_buckets)

        # Permute to (batch, num_heads, num_queries, num_keys)
        bias = bias.permute(0, 3, 1, 2)

        return bias

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        mask: Optional[Tensor] = None,
        return_attention: bool = False,
        chrom_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Apply position-aware self-attention.

        Parameters
        ----------
        x : Tensor
            Input embeddings, shape (batch, num_variants, latent_dim)
        positions : Tensor
            Genomic positions, shape (batch, num_variants)
        mask : Optional[Tensor]
            Attention mask, shape (batch, num_variants)
            True = valid position, False = padding
        return_attention : bool
            Whether to return attention weights (for explainability)
        chrom_ids : Optional[Tensor]
            Chromosome indices, shape (batch, num_variants). When provided,
            two effects:
            (1) ``self.chrom_embedding(chrom_ids)`` is added to ``x`` before
            computing Q/K/V, disambiguating same-coordinate variants on
            different chromosomes; this requires ``num_chromosomes > 0`` at
            construction time.
            (2) cross-chromosome pairs are routed to the dedicated relative-
            position bias bucket. Cross-chromosome attention itself is **not**
            masked, only the position-bias prior changes.

        Returns
        -------
        output : Tensor
            Attended features, shape (batch, num_variants, latent_dim)
        attention_weights : Optional[Tensor]
            Attention weights if return_attention=True,
            shape (batch, num_heads, num_variants, num_variants)
        """
        batch_size, num_variants, _ = x.shape

        # The chromosome-blind layer ignores chromosome ids entirely, so that
        # cross-chromosome pairs fall in distance buckets as they did before
        # the dedicated cross-chromosome bucket existed.
        if not self.chromosome_aware:
            chrom_ids = None

        # Add chromosome embedding to inputs (when configured). This is the
        # absolute-disambiguation half of the chromosome-aware fix and is
        # independent of the relative-bias half below.
        if chrom_ids is not None and self.chrom_embedding is not None:
            x = x + self.chrom_embedding(chrom_ids)

        # Project to Q, K, V
        # Shape: (batch, num_variants, latent_dim)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Reshape for multi-head attention
        # Shape: (batch, num_variants, num_heads, head_dim)
        Q = Q.view(batch_size, num_variants, self.num_heads, self.head_dim)
        K = K.view(batch_size, num_variants, self.num_heads, self.head_dim)
        V = V.view(batch_size, num_variants, self.num_heads, self.head_dim)

        # Transpose to (batch, num_heads, num_variants, head_dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Compute attention scores
        # (batch, num_heads, num_variants, head_dim) @ (batch, num_heads, head_dim, num_variants)
        # -> (batch, num_heads, num_variants, num_variants)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Add relative position bias. When chrom_ids is supplied, cross-
        # chromosome pairs use the dedicated bucket; otherwise the legacy
        # chromosome-blind bucketing is preserved for backward compatibility.
        position_bias = self._compute_position_bias(
            positions, positions,
            query_chroms=chrom_ids, key_chroms=chrom_ids,
        )
        attn_scores = attn_scores + position_bias

        # Apply mask if provided
        if mask is not None:
            # Create attention mask: (batch, 1, 1, num_variants)
            # Broadcasting will expand to (batch, num_heads, num_variants, num_variants)
            attn_mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, num_variants)

            # Set masked positions to large negative value
            attn_scores = attn_scores.masked_fill(~attn_mask, float('-inf'))

        # Softmax over key dimension
        # Shape: (batch, num_heads, num_variants, num_variants)
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Handle all-masked rows (will have NaN after softmax)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        # Apply dropout
        attn_weights_dropout = self.dropout(attn_weights)

        # Apply attention to values
        # (batch, num_heads, num_variants, num_variants) @ (batch, num_heads, num_variants, head_dim)
        # -> (batch, num_heads, num_variants, head_dim)
        attended = torch.matmul(attn_weights_dropout, V)

        # Transpose back to (batch, num_variants, num_heads, head_dim)
        attended = attended.transpose(1, 2)

        # Concatenate heads
        # Shape: (batch, num_variants, latent_dim)
        attended = attended.contiguous().view(batch_size, num_variants, self.latent_dim)

        # Output projection
        output = self.output_proj(attended)

        if return_attention:
            return output, attn_weights
        else:
            return output, None


class MultiLayerAttention(nn.Module):
    """
    Multiple layers of position-aware attention with residual connections.

    Parameters
    ----------
    latent_dim : int
        Dimension of embeddings
    num_heads : int
        Number of attention heads
    num_layers : int
        Number of attention layers (default: 2)
    dropout : float
        Dropout probability
    num_position_buckets : int
        Number of position buckets
    max_distance : int
        Maximum genomic distance
    num_chromosomes : int
        Number of chromosomes for the chromosome embedding (default: 0, none).
    chromosome_aware : bool
        Passed to every ``PositionAwareSparseAttention`` layer (default: True).

    Examples
    --------
    >>> multi_attn = MultiLayerAttention(latent_dim=64, num_heads=4, num_layers=2)
    >>> x = torch.randn(2, 10, 64)
    >>> positions = torch.randint(100, 1000, (2, 10))
    >>> mask = torch.ones(2, 10, dtype=torch.bool)
    >>> output, attn_list = multi_attn(x, positions, mask, return_attention=True)
    >>> len(attn_list)
    2
    """

    def __init__(
        self,
        latent_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_position_buckets: int = 32,
        max_distance: int = 100000,
        num_chromosomes: int = 0,
        chromosome_aware: bool = True,
    ):
        super().__init__()

        self.num_layers = num_layers

        self.attention_layers = nn.ModuleList([
            PositionAwareSparseAttention(
                latent_dim=latent_dim,
                num_heads=num_heads,
                dropout=dropout,
                num_position_buckets=num_position_buckets,
                max_distance=max_distance,
                num_chromosomes=num_chromosomes,
                chromosome_aware=chromosome_aware,
            )
            for _ in range(num_layers)
        ])

        # Layer norm for each layer
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(latent_dim)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        mask: Optional[Tensor] = None,
        return_attention: bool = False,
        chrom_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[list]]:
        """
        Apply multiple attention layers with residual connections.

        Parameters
        ----------
        x : Tensor
            Input embeddings, shape (batch, num_variants, latent_dim)
        positions : Tensor
            Genomic positions, shape (batch, num_variants)
        mask : Optional[Tensor]
            Attention mask, shape (batch, num_variants)
        return_attention : bool
            Whether to return attention weights from all layers
        chrom_ids : Optional[Tensor]
            Chromosome indices, shape (batch, num_variants). Forwarded to each
            ``PositionAwareSparseAttention`` layer.

        Returns
        -------
        output : Tensor
            Final output, shape (batch, num_variants, latent_dim)
        attention_list : Optional[list]
            List of attention weights from each layer if return_attention=True
        """
        attention_list = [] if return_attention else None

        for i, (attn_layer, layer_norm) in enumerate(zip(self.attention_layers, self.layer_norms)):
            # Attention with residual connection
            attn_out, attn_weights = attn_layer(
                x,
                positions,
                mask,
                return_attention=return_attention,
                chrom_ids=chrom_ids,
            )

            # Residual connection + layer norm
            x = layer_norm(x + attn_out)

            if return_attention:
                attention_list.append(attn_weights)

        return x, attention_list
