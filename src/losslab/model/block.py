"""Nanochat pre-norm transformer block.

The upstream nanochat ``Block`` is deliberately small:

    x = x + attention(norm(x), value_embedding, window_size)
    x = x + mlp(norm(x))

Smear/backout, residual/x0 lambdas, and value-embedding lookup live in
``TransformerLM`` so the full stack mirrors nanochat's ``GPT.forward``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import structlog
from flax import nnx

from losslab.config.model_config import ModelConfig
from losslab.model.attention import GroupedQueryAttention
from losslab.model.feedforward import GeGLUFFN, ReLUSquaredMLP, StandardMLP, SwiGLUFFN
from losslab.model.norms import RMSNorm

log = structlog.get_logger(__name__)

_FFN_REGISTRY: dict[str, type] = {
    "relu2": ReLUSquaredMLP,
    "swiglu": SwiGLUFFN,
    "geglu": GeGLUFFN,
    "gelu": StandardMLP,
}


class TransformerBlock(nnx.Module):
    """Pre-norm attention + MLP block matching nanochat."""

    use_remat: bool = False

    def __init__(
        self,
        cfg: ModelConfig,
        layer_idx: int,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        if cfg.ffn_type not in _FFN_REGISTRY:
            available = ", ".join(sorted(_FFN_REGISTRY.keys()))
            raise ValueError(f"Unknown ffn_type '{cfg.ffn_type}'. Available: {available}")

        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps, rngs=rngs)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps, rngs=rngs)
        self.attention = GroupedQueryAttention(cfg, layer_idx, rngs=rngs)
        self.ffn = _FFN_REGISTRY[cfg.ffn_type](cfg, rngs=rngs)

        log.debug(
            "transformer_block.init",
            layer_idx=layer_idx,
            ffn_type=cfg.ffn_type,
            has_value_embedding=cfg.has_value_embedding(layer_idx),
            window_size=cfg.layer_window_size(layer_idx),
        )

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        mask: Optional[jax.Array],
        kv_cache: Optional[Tuple[jax.Array, jax.Array]] = None,
        deterministic: bool = True,
        value_embed: Optional[jax.Array] = None,
        window_size: Optional[int] = None,
    ) -> Tuple[jax.Array, Optional[Tuple[jax.Array, jax.Array]]]:
        if self.use_remat:
            return self._forward_with_remat(
                x, cos, sin, mask, kv_cache, deterministic, value_embed, window_size
            )
        return self._forward(x, cos, sin, mask, kv_cache, deterministic, value_embed, window_size)

    def _forward(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        mask: Optional[jax.Array],
        kv_cache: Optional[Tuple[jax.Array, jax.Array]],
        deterministic: bool,
        value_embed: Optional[jax.Array],
        window_size: Optional[int],
    ) -> Tuple[jax.Array, Optional[Tuple[jax.Array, jax.Array]]]:
        residual = x
        attn_out, new_kv_cache = self.attention(
            self.attn_norm(x),
            cos,
            sin,
            mask,
            kv_cache=kv_cache,
            deterministic=deterministic,
            value_embed=value_embed,
            window_size=window_size,
        )
        x = residual + attn_out

        residual = x
        ffn_out = self.ffn(self.ffn_norm(x), deterministic=deterministic)
        x = residual + ffn_out

        return x, new_kv_cache

    def _forward_with_remat(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        mask: Optional[jax.Array],
        kv_cache: Optional[Tuple[jax.Array, jax.Array]],
        deterministic: bool,
        value_embed: Optional[jax.Array],
        window_size: Optional[int],
    ) -> Tuple[jax.Array, Optional[Tuple[jax.Array, jax.Array]]]:
        @jax.checkpoint
        def _checkpointed(
            x_in: jax.Array,
            cos_in: jax.Array,
            sin_in: jax.Array,
            value_embed_in: Optional[jax.Array],
        ) -> jax.Array:
            x_out, _ = self._forward(
                x_in,
                cos_in,
                sin_in,
                mask,
                None,
                deterministic,
                value_embed_in,
                window_size,
            )
            return x_out

        output = _checkpointed(x, cos, sin, value_embed)

        if kv_cache is not None:
            _, new_kv_cache = self.attention(
                self.attn_norm(x),
                cos,
                sin,
                mask,
                kv_cache=kv_cache,
                deterministic=deterministic,
                value_embed=value_embed,
                window_size=window_size,
            )
        else:
            new_kv_cache = None

        return output, new_kv_cache

    def __repr__(self) -> str:
        return f"TransformerBlock(layer_idx={self.layer_idx}, ffn_type={type(self.ffn).__name__})"
