"""Nanochat decoder-only transformer language model.

This module mirrors upstream nanochat's ``GPT`` architecture:

- token embedding -> parameterless RMSNorm
- top-level smear before the transformer trunk
- per-layer residual and x0 lambdas before each block
- alternating gated value embeddings injected into attention V
- S/L layer window pattern with final layer forced long
- halfway residual backout before final RMSNorm
- untied LM head, fp32 final softcap
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import structlog
from flax import nnx

from losslab.config.model_config import ModelConfig
from losslab.core import device as device_lib
from losslab.model.block import TransformerBlock
from losslab.model.embeddings import RotaryEmbedding, TokenEmbedding
from losslab.model.norms import RMSNorm
from losslab.model.value_embeddings import ValueEmbedding

log = structlog.get_logger(__name__)


class TransformerLM(nnx.Module):
    """Nanochat-faithful decoder-only transformer language model."""

    def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.window_sizes = cfg.layer_window_sizes()

        self.embed = TokenEmbedding(
            cfg.vocab_size,
            cfg.d_model,
            cfg.init_std,
            rngs=rngs,
        )
        self.input_norm = RMSNorm(cfg.d_model, cfg.norm_eps, rngs=rngs)
        self.rope = RotaryEmbedding(
            cfg.d_head,
            cfg.max_seq_len * cfg.rotary_cache_multiplier,
            cfg.rope_base,
        )

        kv_dim = cfg.n_kv_heads * cfg.d_head
        init_bound = math.sqrt(3.0) * (cfg.d_model**-0.5)
        if cfg.use_value_embeddings:
            self.value_embeds = nnx.Dict(
                {
                    str(i): ValueEmbedding(
                        cfg.vocab_size,
                        kv_dim,
                        init_bound=init_bound,
                        rngs=rngs,
                    )
                    for i in range(cfg.n_layers)
                    if cfg.has_value_embedding(i)
                }
            )
        else:
            self.value_embeds = nnx.Dict({})

        self.layers = nnx.List(
            [
                TransformerBlock(
                    cfg,
                    layer_idx=i,
                    rngs=rngs,
                )
                for i in range(cfg.n_layers)
            ]
        )

        if cfg.use_per_layer_scalars:
            if cfg.n_layers == 1:
                resid = jnp.array([1.15], dtype=jnp.float32)
                x0 = jnp.array([0.20], dtype=jnp.float32)
            else:
                depth = jnp.arange(cfg.n_layers, dtype=jnp.float32)
                denom = float(cfg.n_layers - 1)
                resid = 1.15 - (0.10 * depth / denom)
                x0 = 0.20 - (0.15 * depth / denom)
            self.resid_lambdas = nnx.Param(resid)
            self.x0_lambdas = nnx.Param(x0)
        else:
            self.resid_lambdas = None  # type: ignore[assignment]
            self.x0_lambdas = None  # type: ignore[assignment]

        if cfg.use_smear:
            self.smear_gate = nnx.Linear(
                cfg.ve_gate_channels * 2,
                1,
                dtype=device_lib.COMPUTE_DTYPE,
                param_dtype=device_lib.PARAM_DTYPE,
                use_bias=False,
                rngs=rngs,
            )
            self.smear_lambda = nnx.Param(jnp.zeros(()))
            self.backout_lambda = nnx.Param(jnp.array(0.2, dtype=jnp.float32))
        else:
            self.smear_gate = None  # type: ignore[assignment]
            self.smear_lambda = None  # type: ignore[assignment]
            self.backout_lambda = None  # type: ignore[assignment]

        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps, rngs=rngs)

        if not cfg.tie_embeddings:
            self.lm_head = nnx.Linear(
                cfg.d_model,
                cfg.vocab_size,
                dtype=device_lib.COMPUTE_DTYPE,
                param_dtype=device_lib.PARAM_DTYPE,
                use_bias=False,
                rngs=rngs,
            )
        else:
            self.lm_head = None  # type: ignore[assignment]

        self._init_weights_nanochat(rngs)

        log.info(
            "transformer_lm.init",
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_ff=cfg.d_ff,
            ffn_type=cfg.ffn_type,
            window_pattern=cfg.window_pattern,
            window_sizes=self.window_sizes,
            tie_embeddings=cfg.tie_embeddings,
            use_qk_norm=cfg.use_qk_norm,
            qk_scale_factor=cfg.qk_scale_factor,
            logit_softcap=cfg.logit_softcap,
            value_embedding_layers=tuple(self.value_embeds.keys()),
            use_per_layer_scalars=cfg.use_per_layer_scalars,
            use_smear=cfg.use_smear,
            rope_base=cfg.rope_base,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        kv_caches: Optional[List[Tuple[jax.Array, jax.Array]]] = None,
        attention_mask: Optional[jax.Array] = None,
        deterministic: bool = True,
    ) -> Tuple[jax.Array, List[Optional[Tuple[jax.Array, jax.Array]]]]:
        B, S = input_ids.shape

        x = self.embed(input_ids)
        x = self.input_norm(x)

        if self.smear_gate is not None and S > 1:
            gate_width = self.cfg.ve_gate_channels * 2
            gate = self.smear_lambda.get_value().astype(x.dtype)
            gate = gate * jax.nn.sigmoid(self.smear_gate(x[:, 1:, :gate_width]))
            x = jnp.concatenate([x[:, :1], x[:, 1:] + gate * x[:, :-1]], axis=1)

        x0 = x
        cos, sin = self.rope.get_freqs(S)

        mask = None
        if attention_mask is not None:
            causal = jnp.tril(jnp.ones((S, S), dtype=jnp.bool_))
            mask = causal[None, None, :, :]
            pad_mask = attention_mask[:, None, None, :]
            mask = mask & pad_mask

        new_kv_caches: list[Optional[Tuple[jax.Array, jax.Array]]] = []
        backout_layer = self.cfg.n_layers // 2
        x_backout = None
        for i, layer in enumerate(self.layers):
            if self.resid_lambdas is not None:
                resid = self.resid_lambdas.get_value()[i].astype(x.dtype)
                x0_lambda = self.x0_lambdas.get_value()[i].astype(x.dtype)
                x = resid * x + x0_lambda * x0

            ve = None
            key = str(i)
            if key in self.value_embeds:
                ve = self.value_embeds[key](input_ids).astype(x.dtype)

            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(
                x,
                cos,
                sin,
                mask,
                cache,
                deterministic,
                value_embed=ve,
                window_size=self.window_sizes[i],
            )
            new_kv_caches.append(new_cache)

            if i == backout_layer:
                x_backout = x

        if self.backout_lambda is not None and x_backout is not None:
            x = x - self.backout_lambda.get_value().astype(x.dtype) * x_backout

        x = self.final_norm(x)

        if not self.cfg.tie_embeddings:
            logits = self.lm_head(x)
        else:
            logits = self.embed.as_logits(x)

        if self.cfg.output_logits_scale is not None:
            logits = logits * self.cfg.output_logits_scale
        if self.cfg.logit_softcap is not None:
            cap = float(self.cfg.logit_softcap)
            logits = logits.astype(jnp.float32)
            logits = cap * jnp.tanh(logits / cap)

        return logits, new_kv_caches

    def _init_weights_nanochat(self, rngs: nnx.Rngs) -> None:
        """Apply upstream nanochat's initialization scheme."""
        cfg = self.cfg
        s = math.sqrt(3.0) * (cfg.d_model**-0.5)

        self.embed.embed.embedding = nnx.Param(
            jax.random.normal(rngs.params(), (cfg.vocab_size, cfg.d_model)) * 0.8
        )
        if self.lm_head is not None:
            self.lm_head.kernel = nnx.Param(
                jax.random.normal(rngs.params(), self.lm_head.kernel.get_value().shape) * 0.001
            )

        for layer in self.layers:
            attn = layer.attention
            attn.q_proj.kernel = nnx.Param(
                jax.random.uniform(
                    rngs.params(), attn.q_proj.kernel.get_value().shape, minval=-s, maxval=s
                )
            )
            attn.k_proj.kernel = nnx.Param(
                jax.random.uniform(
                    rngs.params(), attn.k_proj.kernel.get_value().shape, minval=-s, maxval=s
                )
            )
            attn.v_proj.kernel = nnx.Param(
                jax.random.uniform(
                    rngs.params(), attn.v_proj.kernel.get_value().shape, minval=-s, maxval=s
                )
            )
            attn.out_proj.kernel = nnx.Param(jnp.zeros_like(attn.out_proj.kernel.get_value()))
            if attn.ve_gate is not None:
                attn.ve_gate.kernel = nnx.Param(
                    jax.random.uniform(
                        rngs.params(),
                        attn.ve_gate.kernel.get_value().shape,
                        minval=0.0,
                        maxval=0.02,
                    )
                )

            if hasattr(layer.ffn, "gate_proj"):
                layer.ffn.gate_proj.kernel = nnx.Param(
                    jax.random.uniform(
                        rngs.params(),
                        layer.ffn.gate_proj.kernel.get_value().shape,
                        minval=-s * 0.4,
                        maxval=s * 0.4,
                    )
                )
            if hasattr(layer.ffn, "down_proj"):
                layer.ffn.down_proj.kernel = nnx.Param(
                    jnp.zeros_like(layer.ffn.down_proj.kernel.get_value())
                )

        for ve in self.value_embeds.values():
            ve.table = nnx.Param(
                jax.random.uniform(rngs.params(), ve.table.get_value().shape, minval=-s, maxval=s)
            )

        log.debug(
            "transformer_lm.init_weights_nanochat",
            n_layers=cfg.n_layers,
            value_embedding_layers=tuple(self.value_embeds.keys()),
        )

    def enable_gradient_checkpointing(self) -> None:
        for layer in self.layers:
            layer.use_remat = True
        log.info("transformer_lm.gradient_checkpointing", enabled=True, n_layers=len(self.layers))

    def disable_gradient_checkpointing(self) -> None:
        for layer in self.layers:
            layer.use_remat = False
        log.info("transformer_lm.gradient_checkpointing", enabled=False, n_layers=len(self.layers))

    def __repr__(self) -> str:
        return (
            f"TransformerLM(\n"
            f"  vocab_size={self.cfg.vocab_size},\n"
            f"  d_model={self.cfg.d_model},\n"
            f"  n_layers={self.cfg.n_layers},\n"
            f"  n_heads={self.cfg.n_heads},\n"
            f"  n_kv_heads={self.cfg.n_kv_heads},\n"
            f"  d_ff={self.cfg.d_ff},\n"
            f"  window_pattern={self.cfg.window_pattern!r},\n"
            f"  ffn_type={self.cfg.ffn_type!r},\n"
            f"  logit_softcap={self.cfg.logit_softcap},\n"
            f")"
        )
