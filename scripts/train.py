#!/usr/bin/env python3
"""Training entry point for losslab.

Usage:
    python scripts/train.py --model-size nano --use-synthetic --total-steps 50
    python scripts/train.py --model-size nano --data-path data/shakespeare_char.h5
    python scripts/train.py --model-size small --device gpu --dtype bfloat16
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
from flax import nnx

from losslab.config import ModelConfig, TrainingConfig, resolve_training_geometry
from losslab.model.param_count import count_params
from losslab.model.transformer import TransformerLM
from losslab.training.trainer import Trainer

logger = structlog.get_logger()


def _slug(value: str) -> str:
    """Return a compact run-name token."""
    return value.lower().replace("/", "-").replace("_", "-").replace(" ", "-").replace(".", "-")


def _dtype_label(dtype: str) -> str:
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype, dtype)


def _dataset_label(data_path: str | None, dataset: str | None, use_synthetic: bool) -> str:
    if use_synthetic or data_path is None:
        if dataset:
            return _slug(dataset.removeprefix("hf:"))
        return "synthetic"
    return _slug(Path(data_path).stem)


def _architecture_label(model_cfg: ModelConfig, override: str | None) -> str:
    if override:
        return _slug(override)
    return f"nanochat-d{model_cfg.n_layers}"


def _batch_label(override: str | None, batch_size: int) -> str:
    if override:
        return _slug(override)
    return f"bs{batch_size}"


def _default_run_name(
    *,
    model_size: str,
    arch: str,
    optimizer: str,
    dataset: str,
    dtype: str,
    batch: str,
    seed: int,
) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return (
        f"{_slug(model_size)}-{arch}-{_slug(optimizer)}-{dataset}-"
        f"{_dtype_label(dtype)}-{batch}-s{seed}-{timestamp}"
    )


def _parse_tags(raw_tags: str) -> list[str]:
    return [tag.strip() for tag in raw_tags.split(",") if tag.strip()]


def _load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        from omegaconf import OmegaConf
    except ImportError as e:
        raise ImportError("omegaconf is required for --config") from e
    cfg = OmegaConf.load(path)
    data = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return dict(data)


def _cfg(config: dict[str, Any], key: str, default: Any = None) -> Any:
    return config.get(key, config.get(key.replace("_", "-"), default))


def _build_parser(config: dict[str, Any]):
    import argparse

    parser = argparse.ArgumentParser(description="Train losslab model")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--arch",
        type=str,
        default=_cfg(config, "arch", "transformer"),
        choices=["transformer"],
        help="Architecture family",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default=_cfg(config, "model_size", "nano"),
        choices=ModelConfig.available_scales(),
        help="Model scale preset",
    )
    parser.add_argument("--learning-rate", type=float, default=_cfg(config, "learning_rate"))
    parser.add_argument("--total-steps", type=int, default=_cfg(config, "total_steps"))
    parser.add_argument("--batch-size", type=int, default=_cfg(config, "batch_size"))
    parser.add_argument("--seq-length", type=int, default=_cfg(config, "seq_length"))
    parser.add_argument(
        "--total-batch-tokens", type=int, default=_cfg(config, "total_batch_tokens")
    )
    parser.add_argument("--peak-flops", type=float, default=_cfg(config, "peak_flops"))
    parser.add_argument("--warmup-steps", type=int, default=_cfg(config, "warmup_steps"))
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=_cfg(config, "gradient_accumulation_steps", 1),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=_cfg(config, "optimizer", "muon"),
        choices=["muon", "adamw"],
        help="Optimizer: muon or adamw",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=_cfg(config, "device", "cpu"),
        choices=["cpu", "gpu", "tpu"],
        help="Device backend",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default=_cfg(config, "checkpoint_dir", "checkpoints/")
    )
    parser.add_argument("--eval-every", type=int, default=_cfg(config, "eval_every"))
    parser.add_argument("--save-every", type=int, default=_cfg(config, "save_every"))
    parser.add_argument("--seed", type=int, default=_cfg(config, "seed", 42))
    parser.add_argument(
        "--dtype",
        type=str,
        default=_cfg(config, "dtype", "float32"),
        choices=["float32", "bfloat16"],
    )
    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        default=bool(_cfg(config, "use_synthetic", False)),
        help="Use synthetic data",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=_cfg(config, "data_path"),
        help="Path to HDF5 token dataset",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=_cfg(config, "dataset"),
        help="Dataset source, e.g. hf:karpathy/climbmix-400b-shuffle",
    )
    parser.add_argument(
        "--dataset-num-shards", type=int, default=_cfg(config, "dataset_num_shards")
    )
    parser.add_argument(
        "--dataset-cache-dir", type=str, default=_cfg(config, "dataset_cache_dir", "data/hf")
    )
    parser.add_argument("--tokenizer-path", type=str, default=_cfg(config, "tokenizer_path"))
    parser.add_argument(
        "--dry-run", action="store_true", default=bool(_cfg(config, "dry_run", False))
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=_cfg(config, "log_every", 10),
        help="Log train metrics every N steps",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=bool(_cfg(config, "wandb", False)),
        help="Log train/eval loss and throughput to Weights & Biases",
    )
    parser.add_argument(
        "--wandb-project", type=str, default=_cfg(config, "wandb_project", "losslab")
    )
    parser.add_argument("--wandb-entity", type=str, default=_cfg(config, "wandb_entity"))
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=_cfg(config, "wandb_mode", "online"),
        choices=["online", "offline", "disabled"],
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        default=_cfg(config, "wandb_tags", ""),
        help="Comma-separated extra W&B tags",
    )
    parser.add_argument("--run-name", type=str, default=_cfg(config, "run_name"))
    parser.add_argument("--arch-label", type=str, default=_cfg(config, "arch_label"))
    parser.add_argument("--batch-label", type=str, default=_cfg(config, "batch_label"))
    parser.add_argument("--hardware-label", type=str, default=_cfg(config, "hardware_label"))
    return parser


def _build_hf_plan(args, geometry):
    if args.dataset != "hf:karpathy/climbmix-400b-shuffle":
        raise ValueError("V1 only supports --dataset hf:karpathy/climbmix-400b-shuffle")
    if args.dataset_num_shards is None:
        raise ValueError("--dataset-num-shards is required for HF parquet training")
    from losslab.data.hf_parquet import (
        build_climbmix_shard_plan,
        estimate_train_shards_needed,
    )

    plan = build_climbmix_shard_plan(
        num_train_shards=args.dataset_num_shards,
        cache_root=args.dataset_cache_dir,
    )
    estimated = estimate_train_shards_needed(geometry.total_training_tokens)
    return plan, estimated


def _dry_run_summary(args, model_cfg: ModelConfig, train_cfg: TrainingConfig, geometry) -> None:
    summary: dict[str, Any] = {
        "arch": args.arch,
        "model_size": args.model_size,
        "vocab_size": model_cfg.vocab_size,
        "seq_length": model_cfg.max_seq_len,
        "batch_size": train_cfg.batch_size,
        "micro_batch_tokens": geometry.micro_batch_tokens,
        "gradient_accumulation_steps": train_cfg.gradient_accumulation_steps,
        "total_batch_tokens": geometry.total_batch_tokens,
        "total_steps": train_cfg.total_steps,
        "total_training_tokens": geometry.total_training_tokens,
        "optimizer": train_cfg.optimizer,
        "dtype": train_cfg.dtype,
        "peak_flops": train_cfg.peak_flops,
        "dataset": args.dataset or ("synthetic" if args.use_synthetic else args.data_path),
        "tokenizer_path": args.tokenizer_path,
        "tokenizer_exists": bool(args.tokenizer_path and Path(args.tokenizer_path).exists()),
    }
    if args.dataset:
        plan, estimated_shards = _build_hf_plan(args, geometry)
        summary.update(
            {
                "dataset_cache_dir": str(plan.cache_dir),
                "dataset_num_shards": len(plan.train_indices),
                "estimated_train_shards_needed": estimated_shards,
                "validation_shard": plan.val_index,
                "train_shards_present": sum(path.exists() for path in plan.train_paths),
                "validation_shard_present": plan.val_path.exists(),
            }
        )
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Main training entry point."""
    import argparse

    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    config = _load_config(pre_args.config)
    parser = _build_parser(config)
    args = parser.parse_args()

    # Build configs
    model_cfg = ModelConfig.for_scale(args.model_size)
    if args.seq_length is not None:
        model_cfg = model_cfg.model_copy(update={"max_seq_len": args.seq_length})

    batch_size = args.batch_size or (2 if args.model_size == "nano" else 8)
    total_steps = args.total_steps or (200 if args.model_size == "nano" else 10000)
    geometry = resolve_training_geometry(
        batch_size=batch_size,
        seq_len=model_cfg.max_seq_len,
        total_steps=total_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        total_batch_tokens=args.total_batch_tokens,
    )

    if args.dry_run:
        train_cfg = TrainingConfig(
            batch_size=batch_size,
            gradient_accumulation_steps=geometry.gradient_accumulation_steps,
            total_steps=total_steps,
            optimizer=args.optimizer,
            dtype=args.dtype,
            total_batch_tokens=geometry.total_batch_tokens,
            peak_flops=args.peak_flops,
            learning_rate=args.learning_rate or 3e-4,
        )
        _dry_run_summary(args, model_cfg, train_cfg, geometry)
        return

    # ── Device setup (must happen before any JAX computation) ──────────
    from losslab.core.device import setup_device

    setup_device(args.device)

    dataset_label = _dataset_label(args.data_path, args.dataset, args.use_synthetic)
    arch_label = _architecture_label(model_cfg, args.arch_label)
    hardware_label = args.hardware_label or args.device
    batch_label = (
        _slug(args.batch_label) if args.batch_label else f"tok{geometry.total_batch_tokens}"
    )
    run_name = args.run_name or _default_run_name(
        model_size=args.model_size,
        arch=arch_label,
        optimizer=args.optimizer,
        dataset=dataset_label,
        dtype=args.dtype,
        batch=batch_label,
        seed=args.seed,
    )
    auto_tags = [
        f"arch:{arch_label}",
        f"scale:{args.model_size}",
        "stack:jax",
        f"optimizer:{args.optimizer}",
        f"dataset:{dataset_label}",
        f"hardware:{hardware_label}",
        f"dtype:{_dtype_label(args.dtype)}",
        f"batch:{batch_label}",
    ]
    wandb_tags = list(dict.fromkeys([*auto_tags, *_parse_tags(args.wandb_tags)]))

    train_cfg = TrainingConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=geometry.gradient_accumulation_steps,
        learning_rate=args.learning_rate or 3e-4,
        total_steps=total_steps,
        total_batch_tokens=geometry.total_batch_tokens,
        peak_flops=args.peak_flops,
        warmup_steps=args.warmup_steps or (0 if args.model_size == "nano" else 100),
        optimizer=args.optimizer,
        checkpoint_dir=args.checkpoint_dir,
        eval_every_steps=args.eval_every or 100,
        save_every_steps=args.save_every or 500,
        log_every_steps=args.log_every,
        dtype=args.dtype,
        param_dtype="float32",
        weight_decay=0.1 if args.model_size != "nano" else 0.0,
        use_wandb=args.wandb and args.wandb_mode != "disabled",
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=run_name,
        wandb_mode=args.wandb_mode,
        wandb_tags=wandb_tags,
    )

    logger.info(
        "config",
        model_size=args.model_size,
        device=args.device,
        optimizer=args.optimizer,
        dtype=args.dtype,
        total_steps=train_cfg.total_steps,
        batch_size=train_cfg.batch_size,
        arch_label=arch_label,
        batch_label=batch_label,
        micro_batch_tokens=geometry.micro_batch_tokens,
        gradient_accumulation_steps=geometry.gradient_accumulation_steps,
        total_batch_tokens=geometry.total_batch_tokens,
        total_training_tokens=geometry.total_training_tokens,
        run_name=run_name,
        wandb_enabled=train_cfg.use_wandb,
    )

    hf_plan = None
    hf_tokenizer = None
    if args.dataset is not None and not args.use_synthetic:
        if args.tokenizer_path is None:
            raise ValueError("--tokenizer-path is required for HF parquet training")
        from losslab.data.hf_parquet import ensure_shards
        from losslab.tokenizer.hf_tokenizer import HFTokenizer

        hf_plan, _estimated_shards = _build_hf_plan(args, geometry)
        hf_tokenizer = HFTokenizer.from_file(args.tokenizer_path)
        if hf_tokenizer.vocab_size != model_cfg.vocab_size:
            raise ValueError(
                f"tokenizer vocab_size {hf_tokenizer.vocab_size} does not match "
                f"model vocab_size {model_cfg.vocab_size}"
            )
        ensure_shards(hf_plan)

    # Build model
    rngs = nnx.Rngs(params=args.seed, dropout=args.seed + 1)
    model = TransformerLM(model_cfg, rngs=rngs)

    param_counts = count_params(model)
    logger.info("model_built", **{k: f"{v:,}" for k, v in param_counts.items()})

    # Build data loaders
    if args.use_synthetic or (args.data_path is None and args.dataset is None):
        # Synthetic data loader — generate S+1 tokens so labels can be shifted by 1.
        # labels[t] = token[t+1], matching TokenDataset's pre-shifted convention.
        def synthetic_loader():
            rng = jax.random.PRNGKey(args.seed + 100)
            seq_len = model_cfg.max_seq_len
            while True:
                rng, batch_rng = jax.random.split(rng)
                ids = jax.random.randint(
                    batch_rng, (train_cfg.batch_size, seq_len + 1), 0, model_cfg.vocab_size
                )
                yield {
                    "input_ids": ids[:, :-1],  # [B, S]
                    "labels": ids[:, 1:],  # [B, S] pre-shifted
                    "attention_mask": jnp.ones((train_cfg.batch_size, seq_len), jnp.int32),
                }

        train_loader = synthetic_loader()
        val_loader = synthetic_loader()
        logger.info("using_synthetic_data")
    elif args.data_path is not None:
        from losslab.data.dataset import TokenDataset
        from losslab.data.loader import build_dataloader

        train_ds = TokenDataset(args.data_path, model_cfg.max_seq_len, split="train")
        val_ds = TokenDataset(args.data_path, model_cfg.max_seq_len, split="val")
        train_loader = build_dataloader(
            train_ds, train_cfg.batch_size, shuffle=True, seed=args.seed
        )
        val_loader = build_dataloader(val_ds, train_cfg.batch_size, shuffle=False, seed=args.seed)
    else:
        from losslab.data.hf_parquet import build_hf_parquet_dataloader

        assert hf_plan is not None
        assert hf_tokenizer is not None
        train_loader = build_hf_parquet_dataloader(
            hf_plan.train_paths,
            hf_tokenizer,
            batch_size=train_cfg.batch_size,
            seq_len=model_cfg.max_seq_len,
        )
        val_loader = build_hf_parquet_dataloader(
            [hf_plan.val_path],
            hf_tokenizer,
            batch_size=train_cfg.batch_size,
            seq_len=model_cfg.max_seq_len,
        )

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
    )

    results = trainer.train()
    logger.info("training_finished", **results)


if __name__ == "__main__":
    main()
