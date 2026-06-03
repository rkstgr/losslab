"""Model architecture configuration for losslab.

Faithful nanochat port configuration: defaults match nanochat's architectural
choices exactly (relu², parameterless RMSNorm, rope_base=100000, untied
embeddings, QK RMS norm, final logit softcap, alternating gated value
embeddings, residual/x0 layer scalars, nanochat window-pattern attention, and
top-level smear/backout token mixing).

Predefined scale presets are available via :meth:`ModelConfig.for_scale`
and :meth:`ModelConfig.from_depth`. Public benchmark presets use stable
target-scale names (``nano``, ``100m``, ``300m``, ``1b``, ``7b``) rather
than upstream-specific names such as nanochat depth.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator, computed_field


def _round_up_to_multiple(value: int, multiple: int) -> int:
    """Round *value* up to the nearest multiple of *multiple*."""
    return math.ceil(value / multiple) * multiple


class ModelConfig(BaseModel):
    """Transformer model architecture configuration.

    Defaults are set to match nanochat's architectural choices:
    - relu² MLP activation (no gating branch)
    - Parameterless RMSNorm (no learned scale)
    - QK RMS normalization with 1.2x scale applied to both Q and K
    - Final LM logit softcap at 15.0 before loss
    - Alternating per-layer value embeddings gated into V
    - Per-layer residual/x0 scalars before each block
    - Top-level smear/backout token mixing
    - Sliding-window pattern ``SSSL`` with final layer forced to long context
    - rope_base = 100000
    - Untied input/output embeddings
    """

    # ------------------------------------------------------------------
    # Vocabulary and dimensions
    # ------------------------------------------------------------------
    vocab_size: int = Field(
        default=32000,
        ge=1,
        le=1_000_000,
        description="Size of the token vocabulary.",
    )
    d_model: int = Field(
        default=512,
        ge=1,
        le=65536,
        description="Hidden dimension of the transformer.",
    )
    n_layers: int = Field(
        default=6,
        ge=1,
        le=1024,
        description="Number of transformer decoder layers.",
    )
    n_heads: int = Field(
        default=8,
        ge=1,
        le=1024,
        description="Number of query attention heads.",
    )
    n_kv_heads: int = Field(
        default=8,
        ge=1,
        le=1024,
        description="Number of key/value attention heads (for GQA / MQA).",
    )
    d_ff: Optional[int] = Field(
        default=None,
        ge=1,
        le=262144,
        description=(
            "Feed-forward intermediate dimension. When None it is "
            "automatically computed from d_model and ffn_type."
        ),
    )
    max_seq_len: int = Field(
        default=2048,
        ge=1,
        le=1_048_576,
        description="Maximum sequence length the model can process.",
    )

    # ------------------------------------------------------------------
    # Regularization
    # ------------------------------------------------------------------
    dropout_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Dropout probability applied throughout the model.",
    )

    # ------------------------------------------------------------------
    # Normalization — nanochat: parameterless RMSNorm, no learned scale
    # ------------------------------------------------------------------
    norm_eps: float = Field(
        default=1e-6,
        gt=0.0,
        le=1e-1,
        description="Epsilon for RMSNorm numerical stability.",
    )
    norm_type: Literal["rmsnorm", "layernorm"] = Field(
        default="rmsnorm",
        description='Normalization type. "rmsnorm" is parameterless in losslab.',
    )

    # ------------------------------------------------------------------
    # FFN — nanochat default: relu² (x * relu(x)), no gating branch
    # ------------------------------------------------------------------
    ffn_type: Literal["relu2", "swiglu", "geglu", "gelu"] = Field(
        default="relu2",
        description=(
            'Feed-forward block type. "relu2" is nanochat default: '
            "x * relu(x) with d_ff = 4 * d_model."
        ),
    )

    # ------------------------------------------------------------------
    # Positional encoding — nanochat uses rope_base=100000
    # ------------------------------------------------------------------
    pos_encoding: Literal["rope", "learned"] = Field(
        default="rope",
        description="Positional encoding scheme.",
    )
    rope_base: float = Field(
        default=100_000.0,
        gt=0.0,
        description="Base frequency for Rotary Position Embeddings (nanochat: 100000).",
    )

    # ------------------------------------------------------------------
    # Embeddings — nanochat: untied (separate input/output embeddings)
    # ------------------------------------------------------------------
    tie_embeddings: bool = Field(
        default=False,
        description="Whether to tie input and output embedding weights (nanochat: False).",
    )
    use_bias: bool = Field(
        default=False,
        description="Whether to use bias terms in linear projections.",
    )
    init_std: float = Field(
        default=0.02,
        gt=0.0,
        le=1.0,
        description="Standard deviation for weight initialization.",
    )

    # ------------------------------------------------------------------
    # QK normalization — nanochat: L2 norm Q and K, then scale by 1.2/sqrt(d_head)
    # ------------------------------------------------------------------
    use_qk_norm: bool = Field(
        default=True,
        description="Apply L2 normalization to Q and K before attention.",
    )
    qk_scale_factor: float = Field(
        default=1.2,
        gt=0.0,
        le=10.0,
        description=("Multiplier applied to both Q and K after QK RMSNorm. nanochat uses 1.2."),
    )

    # ------------------------------------------------------------------
    # Final logit softcap — nanochat: 15 * tanh(logits / 15) before loss
    # ------------------------------------------------------------------
    logit_softcap: Optional[float] = Field(
        default=15.0,
        gt=0.0,
        description="Softcap applied to final LM logits before loss (nanochat: 15.0).",
    )
    attention_logit_softcap: Optional[float] = Field(
        default=None,
        gt=0.0,
        description=(
            "Optional experimental softcap on attention scores before softmax. "
            "Disabled by default so full causal training can use fused attention."
        ),
    )

    # ------------------------------------------------------------------
    # Output logit scaling (Gemma-style, optional)
    # ------------------------------------------------------------------
    output_logits_scale: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional scaling factor applied to LM head logits before loss.",
    )

    # ------------------------------------------------------------------
    # Value embeddings — nanochat-specific: per-token learned residual
    # ------------------------------------------------------------------
    use_value_embeddings: bool = Field(
        default=True,
        description=("Use nanochat alternating per-layer value embeddings gated into attention V."),
    )
    ve_gate_channels: int = Field(
        default=12,
        ge=1,
        le=4096,
        description="Number of leading channels used for nanochat value-embedding gates.",
    )

    # ------------------------------------------------------------------
    # Per-layer scalars — nanochat: learnable scale on attn and FFN outputs
    # ------------------------------------------------------------------
    use_per_layer_scalars: bool = Field(
        default=True,
        description=("Use nanochat residual and x0 scalar vectors before each block."),
    )

    # ------------------------------------------------------------------
    # Smear/Backout token mixing — nanochat-specific
    # ------------------------------------------------------------------
    use_smear: bool = Field(
        default=True,
        description=(
            "Apply nanochat top-level smear before the trunk and backout before final norm."
        ),
    )

    # ------------------------------------------------------------------
    # Sliding window attention — nanochat pattern by default
    # ------------------------------------------------------------------
    window_pattern: Optional[str] = Field(
        default="SSSL",
        description=(
            "Nanochat layer window pattern. Characters: S=short context, "
            "L=long/full context. Pattern is tiled and final layer is forced to L. "
            "Set None to use sliding_window_size or full causal attention."
        ),
    )
    sliding_window_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=1_048_576,
        description=(
            "Local attention window size. None = full causal attention. "
            "When set, tokens only attend to the last sliding_window_size positions."
        ),
    )
    n_global_tokens: int = Field(
        default=0,
        ge=0,
        le=1024,
        description=(
            "Number of leading global tokens (e.g., BOS) that can be "
            "attended to from anywhere regardless of window size."
        ),
    )
    rotary_cache_multiplier: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Multiplier for precomputed RoPE cache length (nanochat: 10).",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("n_kv_heads")
    @classmethod
    def _n_kv_heads_divides_n_heads(cls, v: int, info) -> int:
        n_heads = info.data.get("n_heads")
        if n_heads is not None and n_heads % v != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({v}).")
        return v

    @field_validator("d_model")
    @classmethod
    def _d_model_divisible_by_n_heads(cls, v: int, info) -> int:
        n_heads = info.data.get("n_heads")
        if n_heads is not None and v % n_heads != 0:
            raise ValueError(f"d_model ({v}) must be divisible by n_heads ({n_heads}).")
        return v

    @field_validator("window_pattern")
    @classmethod
    def _window_pattern_valid(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        pattern = v.upper()
        if not pattern:
            raise ValueError("window_pattern cannot be empty; use None for full attention")
        if any(ch not in {"S", "L"} for ch in pattern):
            raise ValueError("window_pattern may only contain 'S' and 'L'")
        return pattern

    @model_validator(mode="after")
    def _auto_compute_d_ff(self) -> "ModelConfig":
        """Auto-compute d_ff when not provided.

        - relu2 / gelu / standard MLP: 4 * d_model (no gating overhead)
        - swiglu / geglu: ceil(2/3 * 4 * d_model) rounded to multiple of 256
          (compensates for the three-matrix structure)
        """
        if self.d_ff is None:
            if self.ffn_type in ("swiglu", "geglu"):
                raw = int(2.0 / 3.0 * 4 * self.d_model)
                self.d_ff = _round_up_to_multiple(raw, 256)
            else:
                # relu2 and gelu: standard 4x expansion
                self.d_ff = 4 * self.d_model
        return self

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @computed_field  # type: ignore[misc]
    @property
    def d_head(self) -> int:
        """Per-head dimension: d_model // n_heads."""
        return self.d_model // self.n_heads

    @computed_field  # type: ignore[misc]
    @property
    def n_groups(self) -> int:
        """Query groups per KV head: n_heads // n_kv_heads."""
        return self.n_heads // self.n_kv_heads

    @computed_field  # type: ignore[misc]
    @property
    def is_gqa(self) -> bool:
        """True when grouped-query attention is active."""
        return self.n_kv_heads < self.n_heads

    @property
    def short_window_size(self) -> int:
        """Nanochat short-window size for this context length."""
        return _round_up_to_multiple(math.ceil(self.max_seq_len / 4), 128)

    def has_value_embedding(self, layer_idx: int) -> bool:
        """Return whether nanochat uses a value embedding on this layer."""
        if not self.use_value_embeddings:
            return False
        return layer_idx % 2 == (self.n_layers - 1) % 2

    def layer_window_size(self, layer_idx: int) -> Optional[int]:
        """Return this layer's left-context window, or None for full context."""
        if self.window_pattern is not None:
            ch = self.window_pattern[layer_idx % len(self.window_pattern)]
            if layer_idx == self.n_layers - 1:
                ch = "L"
            return self.short_window_size if ch == "S" else None
        return self.sliding_window_size

    def layer_window_sizes(self) -> tuple[Optional[int], ...]:
        """Return the per-layer attention windows used by nanochat."""
        return tuple(self.layer_window_size(i) for i in range(self.n_layers))

    # ------------------------------------------------------------------
    # Factory class methods
    # ------------------------------------------------------------------

    @classmethod
    def for_scale(cls, name: str, **overrides) -> "ModelConfig":
        """Return a ModelConfig for a predefined model scale.

        All presets use nanochat-faithful defaults (relu², parameterless
        RMSNorm, rope_base=100000, untied embeddings).

        Parameters
        ----------
        name:
            One of the benchmark presets ``"nano"``, ``"100m"``,
            ``"300m"``, ``"1b"``, or ``"7b"``. Legacy convenience names
            ``"small"``, ``"medium"``, ``"large"``, and ``"xlarge"`` are
            still accepted for old smoke tests and configs.
        **overrides:
            Any additional keyword arguments override preset values.
        """
        presets: dict[str, dict] = {
            # Tiny char-level model for laptop iteration and CI. This is not
            # intended to be part of the scientific scale comparison.
            "nano": dict(
                vocab_size=256,
                d_model=128,
                n_layers=4,
                n_heads=4,
                n_kv_heads=4,
                max_seq_len=64,
            ),
            # Benchmark presets. The names are target buckets; benchmark
            # reports must always include the exact trainable parameter count.
            "100m": dict(
                vocab_size=32768,
                d_model=768,
                n_layers=12,
                n_heads=6,
                n_kv_heads=6,
                max_seq_len=2048,
                window_pattern="SSSL",
            ),
            "nanochat-d12": dict(
                vocab_size=32768,
                d_model=768,
                n_layers=12,
                n_heads=6,
                n_kv_heads=6,
                max_seq_len=2048,
                window_pattern="SSSL",
            ),
            "300m": dict(
                vocab_size=32768,
                d_model=1024,
                n_layers=24,
                n_heads=8,
                n_kv_heads=8,
                max_seq_len=2048,
                window_pattern="SSSL",
            ),
            "1b": dict(
                vocab_size=32768,
                d_model=1536,
                n_layers=36,
                n_heads=12,
                n_kv_heads=12,
                max_seq_len=2048,
                window_pattern="SSSL",
            ),
            "7b": dict(
                vocab_size=32768,
                d_model=4096,
                n_layers=32,
                n_heads=32,
                n_kv_heads=32,
                max_seq_len=4096,
                window_pattern="SSSL",
            ),
            # Legacy presets retained so older scripts/tests can continue to
            # use small local models without accidentally constructing 100M+
            # parameter models.
            "small": dict(
                d_model=512,
                n_layers=6,
                n_heads=8,
                n_kv_heads=8,
                max_seq_len=2048,
            ),
            "medium": dict(
                d_model=1024,
                n_layers=12,
                n_heads=16,
                n_kv_heads=8,
                max_seq_len=2048,
            ),
            "large": dict(
                d_model=2048,
                n_layers=24,
                n_heads=32,
                n_kv_heads=8,
                max_seq_len=4096,
            ),
            "xlarge": dict(
                d_model=4096,
                n_layers=32,
                n_heads=32,
                n_kv_heads=8,
                max_seq_len=4096,
            ),
        }
        normalized_name = name.lower().replace("_", "-")
        aliases = {
            "100-m": "100m",
            "300-m": "300m",
            "1-b": "1b",
            "7-b": "7b",
            "d12": "nanochat-d12",
            "nanochat_d12": "nanochat-d12",
        }
        normalized_name = aliases.get(normalized_name, normalized_name)
        if normalized_name not in presets:
            available = ", ".join(cls.available_scales())
            raise ValueError(f"Unknown scale preset '{name}'. Available presets: {available}")
        params = {**presets[normalized_name], **overrides}
        return cls(**params)

    @classmethod
    def available_scales(cls) -> tuple[str, ...]:
        """Return public and legacy scale preset names."""
        return (
            "nano",
            "100m",
            "300m",
            "1b",
            "7b",
            "nanochat-d12",
            "small",
            "medium",
            "large",
            "xlarge",
        )

    @classmethod
    def from_depth(
        cls,
        n_layers: int,
        d_model: int,
        *,
        n_heads: int = 8,
        n_kv_heads: Optional[int] = None,
        vocab_size: int = 32000,
        max_seq_len: int = 2048,
        **overrides,
    ) -> "ModelConfig":
        """Construct a ModelConfig from depth + width, auto-sizing other dims.

        This factory mirrors nanochat's from_depth() convention where model
        size is specified by (n_layers, d_model) and all derived dimensions
        (d_head, d_ff, n_kv_heads) are computed automatically.

        Parameters
        ----------
        n_layers:
            Number of transformer layers.
        d_model:
            Hidden dimension.
        n_heads:
            Number of query heads.
        n_kv_heads:
            KV heads for GQA. Defaults to n_heads (MHA).
        vocab_size:
            Vocabulary size.
        max_seq_len:
            Maximum sequence length.
        **overrides:
            Additional field overrides.
        """
        if n_kv_heads is None:
            n_kv_heads = n_heads
        params = dict(
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
        )
        params.update(overrides)
        return cls(**params)
