from __future__ import annotations

import jax.numpy as jnp
from flax import nnx

from losslab.config import ModelConfig, TrainingConfig
from losslab.model.transformer import TransformerLM
from losslab.training.trainer import Trainer


class CountingLoader:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.count = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.count += 1
        ids = jnp.arange(self.cfg.max_seq_len + 1, dtype=jnp.int32)[None, :] % self.cfg.vocab_size
        return {
            "input_ids": ids[:, :-1],
            "labels": ids[:, 1:],
            "attention_mask": jnp.ones((1, self.cfg.max_seq_len), dtype=jnp.int32),
        }


def test_trainer_consumes_accumulated_micro_batches(tmp_path):
    cfg = ModelConfig(
        vocab_size=32,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        max_seq_len=8,
        use_value_embeddings=False,
        use_per_layer_scalars=False,
        use_smear=False,
    )
    model = TransformerLM(cfg, rngs=nnx.Rngs(params=0, dropout=1))
    loader = CountingLoader(cfg)
    train_cfg = TrainingConfig(
        batch_size=1,
        gradient_accumulation_steps=3,
        total_steps=2,
        warmup_steps=0,
        learning_rate=1e-3,
        checkpoint_dir=str(tmp_path / "ckpt"),
        save_every_steps=100,
        eval_every_steps=100,
        use_wandb=False,
    )
    trainer = Trainer(model, iter(loader), None, cfg, train_cfg)
    trainer.train()
    assert loader.count == 6
