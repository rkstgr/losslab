"""Training batch geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingGeometry:
    batch_size: int
    seq_len: int
    gradient_accumulation_steps: int
    micro_batch_tokens: int
    total_batch_tokens: int
    total_steps: int
    total_training_tokens: int


def resolve_training_geometry(
    *,
    batch_size: int,
    seq_len: int,
    total_steps: int,
    gradient_accumulation_steps: int = 1,
    total_batch_tokens: int | None = None,
) -> TrainingGeometry:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")

    micro_batch_tokens = batch_size * seq_len
    if total_batch_tokens is not None:
        if total_batch_tokens <= 0:
            raise ValueError("total_batch_tokens must be positive")
        if total_batch_tokens % micro_batch_tokens != 0:
            raise ValueError(
                "total_batch_tokens must be divisible by batch_size * seq_len "
                f"({micro_batch_tokens})"
            )
        gradient_accumulation_steps = total_batch_tokens // micro_batch_tokens
    else:
        total_batch_tokens = micro_batch_tokens * gradient_accumulation_steps

    return TrainingGeometry(
        batch_size=batch_size,
        seq_len=seq_len,
        gradient_accumulation_steps=gradient_accumulation_steps,
        micro_batch_tokens=micro_batch_tokens,
        total_batch_tokens=total_batch_tokens,
        total_steps=total_steps,
        total_training_tokens=total_steps * total_batch_tokens,
    )
