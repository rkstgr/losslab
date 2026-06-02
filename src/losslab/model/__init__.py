"""Model components for losslab transformer.

Nanochat-faithful architecture:
- RMSNorm: parameterless (no gamma)
- ReLUSquaredMLP: default FFN (x * relu(x))
- GroupedQueryAttention: QK norm + softcap + sliding window
- ValueEmbedding: per-token value residual
- Smear / Backout: causal token-mixing
"""

from losslab.model.norms import RMSNorm, LayerNorm
from losslab.model.embeddings import TokenEmbedding, RotaryEmbedding
from losslab.model.attention import GroupedQueryAttention
from losslab.model.feedforward import (
    ReLUSquaredMLP, SwiGLUFFN, GeGLUFFN, StandardMLP,
)
from losslab.model.value_embeddings import ValueEmbedding
from losslab.model.token_mixing import Smear, Backout
from losslab.model.block import TransformerBlock
from losslab.model.transformer import TransformerLM
from losslab.model.param_count import count_params, estimate_flops_per_token, compute_mfu

__all__ = [
    # Norms
    "RMSNorm",
    "LayerNorm",
    # Embeddings
    "TokenEmbedding",
    "RotaryEmbedding",
    "ValueEmbedding",
    # Attention
    "GroupedQueryAttention",
    # FFN variants
    "ReLUSquaredMLP",
    "SwiGLUFFN",
    "GeGLUFFN",
    "StandardMLP",
    # Token mixing
    "Smear",
    "Backout",
    # Blocks
    "TransformerBlock",
    "TransformerLM",
    # Utilities
    "count_params",
    "estimate_flops_per_token",
    "compute_mfu",
]
