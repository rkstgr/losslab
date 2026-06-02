from __future__ import annotations

import pytest

from losslab.config.training_geometry import resolve_training_geometry


def test_total_batch_tokens_computes_accumulation():
    geometry = resolve_training_geometry(
        batch_size=8,
        seq_len=2048,
        total_steps=10,
        gradient_accumulation_steps=1,
        total_batch_tokens=524288,
    )
    assert geometry.micro_batch_tokens == 16384
    assert geometry.gradient_accumulation_steps == 32
    assert geometry.total_training_tokens == 5_242_880


def test_total_batch_tokens_must_be_divisible():
    with pytest.raises(ValueError, match="divisible"):
        resolve_training_geometry(
            batch_size=3,
            seq_len=10,
            total_steps=1,
            total_batch_tokens=64,
        )


def test_explicit_accumulation_used_without_total_batch_tokens():
    geometry = resolve_training_geometry(
        batch_size=2,
        seq_len=16,
        total_steps=4,
        gradient_accumulation_steps=3,
    )
    assert geometry.total_batch_tokens == 96
    assert geometry.total_training_tokens == 384
