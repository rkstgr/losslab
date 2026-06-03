#!/usr/bin/env python3
"""Benchmark comparison script for losslab.

Measures throughput (tokens/sec) across model sizes and optionally runs
a scaling experiment, writing results as JSON and markdown summary.

Usage:
    python scripts/benchmark_parity.py --device cpu --model_sizes nano --output_dir results/bench
    python scripts/benchmark_parity.py --device gpu --model_sizes nano,100m,300m --run_scaling
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jax
import jax.numpy as jnp
import numpy as np
import structlog
from flax import nnx

from losslab.config import ModelConfig, TrainingConfig
from losslab.core.device import setup_device, device_info
from losslab.model.transformer import TransformerLM
from losslab.model.param_count import count_params, estimate_flops_per_token, compute_mfu
from losslab.training.loss import cross_entropy_loss

logger = structlog.get_logger()

# H100 SXM bf16 dense peak (matches nanochat's get_peak_flops). Override with
# --peak_flops for other hardware (e.g. RTX 3050 fp32 ~9e12, A100 bf16 ~312e12).
_DEFAULT_PEAK_FLOPS = 989.0e12


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _benchmark_throughput(
    model_cfg: ModelConfig,
    scale_name: str,
    batch_size: int,
    n_steps: int,
    warmup_steps: int,
    peak_flops: float,
) -> dict:
    """Benchmark forward+backward throughput for a model config.

    Returns a dict with model info, tokens/sec, and MFU.
    """
    rngs = nnx.Rngs(params=42, dropout=43)
    model = TransformerLM(model_cfg, rngs=rngs)
    n_params = count_params(model).get("total", 0)
    flops_per_token = estimate_flops_per_token(model_cfg)

    # Dummy optimizer for realistic memory/compute
    import optax
    tx = optax.adamw(learning_rate=1e-4)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    @nnx.jit
    def train_step(model, optimizer, batch):
        def loss_fn(m):
            logits, _ = m(batch["input_ids"], deterministic=False)
            loss, metrics = cross_entropy_loss(logits[:, :-1, :], batch["labels"][:, :-1])
            return loss, metrics

        (loss, _), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)
        return loss

    rng = jax.random.PRNGKey(0)

    def make_batch():
        nonlocal rng
        rng, k = jax.random.split(rng)
        ids = jax.random.randint(k, (batch_size, model_cfg.max_seq_len + 1), 0, model_cfg.vocab_size)
        return {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}

    # First step pays JIT compilation — time it separately.
    compile_start = time.perf_counter()
    loss = train_step(model, optimizer, make_batch())
    jax.block_until_ready(loss)
    compile_time = time.perf_counter() - compile_start

    # Remaining warmup (steady-state, not timed)
    for _ in range(max(warmup_steps - 1, 0)):
        loss = train_step(model, optimizer, make_batch())
    jax.block_until_ready(loss)

    # Timed steady-state run
    start = time.perf_counter()
    for _ in range(n_steps):
        loss = train_step(model, optimizer, make_batch())
    jax.block_until_ready(loss)
    elapsed = time.perf_counter() - start

    tokens_total = n_steps * batch_size * model_cfg.max_seq_len
    tps = tokens_total / max(elapsed, 1e-9)

    try:
        mfu = compute_mfu(tps, model_cfg, peak_flops=peak_flops)
    except Exception:
        mfu = 0.0

    return {
        "scale": scale_name,
        "shape": f"d{model_cfg.d_model}_l{model_cfg.n_layers}",
        "model_size_name": f"{scale_name}:d{model_cfg.d_model}_l{model_cfg.n_layers}",
        "d_model": model_cfg.d_model,
        "n_layers": model_cfg.n_layers,
        "n_params": n_params,
        "batch_size": batch_size,
        "seq_len": model_cfg.max_seq_len,
        "n_steps": n_steps,
        "wall_time_s": round(elapsed, 3),
        "compile_time_s": round(compile_time, 3),
        "tokens_per_second": round(tps, 1),
        "flops_per_token": flops_per_token,
        "peak_flops": peak_flops,
        "mfu": round(mfu, 4),
        "final_loss": float(loss),
    }


def _write_markdown_summary(results: list[dict], output_dir: Path, dev_info: dict) -> Path:
    """Write a markdown summary of benchmark results."""
    md_path = output_dir / "benchmark_summary.md"
    with open(md_path, "w") as f:
        f.write("# losslab Benchmark Results\n\n")
        f.write("## Environment\n\n")
        for k, v in dev_info.items():
            f.write(f"- {k}: {v}\n")
        f.write("\n## Throughput\n\n")
        f.write("| Scale | Shape | Params | Seq Len | Batch | Tok/s | MFU | Wall (s) | Compile (s) |\n")
        f.write("|-------|-------|--------|---------|-------|-------|-----|----------|-------------|\n")
        for r in results:
            params = r["n_params"]
            if params >= 1e6:
                params_str = f"{params / 1e6:.1f}M"
            elif params >= 1e3:
                params_str = f"{params / 1e3:.1f}K"
            else:
                params_str = str(params)
            f.write(
                f"| {r['scale']} | {r['shape']} | {params_str} | {r['seq_len']} | "
                f"{r['batch_size']} | {r['tokens_per_second']:,.0f} | "
                f"{r['mfu']:.2%} | {r['wall_time_s']:.1f} | {r.get('compile_time_s', 0):.1f} |\n"
            )
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="losslab throughput benchmark")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "gpu", "tpu"],
        help="Device to benchmark on (default: cpu).",
    )
    parser.add_argument(
        "--model_sizes",
        type=str,
        default="nano,100m",
        help="Comma-separated model scale presets (default: nano,100m).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for benchmarking (default: 4).",
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=20,
        help="Number of timed training steps (default: 20).",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=3,
        help="Number of warmup steps before timing (default: 3).",
    )
    parser.add_argument(
        "--peak_flops",
        type=float,
        default=_DEFAULT_PEAK_FLOPS,
        help=f"Hardware peak FLOPS for MFU (default: {_DEFAULT_PEAK_FLOPS:.1e}).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/benchmark",
        help="Directory to write results (default: results/benchmark).",
    )
    parser.add_argument(
        "--run_scaling",
        action="store_true",
        help="Also run a small scaling experiment after throughput benchmarks.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset HDF5 path (optional; uses synthetic data if not set).",
    )
    args = parser.parse_args()

    setup_device(args.device)
    dev_info = device_info()
    dev_info["git_commit"] = _git_commit()
    dev_info["peak_flops"] = args.peak_flops
    logger.info("benchmark_start", **dev_info)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_sizes = [s.strip() for s in args.model_sizes.split(",")]

    # ── Throughput benchmarks ─────────────────────────────────────
    results: list[dict] = []
    for size_name in model_sizes:
        logger.info("benchmarking", model_size=size_name)
        model_cfg = ModelConfig.for_scale(size_name)
        result = _benchmark_throughput(
            model_cfg=model_cfg,
            scale_name=size_name,
            batch_size=args.batch_size,
            n_steps=args.n_steps,
            warmup_steps=args.warmup_steps,
            peak_flops=args.peak_flops,
        )
        results.append(result)
        logger.info(
            "benchmark_result",
            model=result["model_size_name"],
            n_params=result["n_params"],
            tok_per_sec=int(result["tokens_per_second"]),
            mfu=round(result["mfu"], 4),
        )

    # Write JSON results
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump({"device_info": dev_info, "results": results}, f, indent=2, default=str)

    # Write markdown summary
    md_path = _write_markdown_summary(results, output_dir, dev_info)

    print(f"\nBenchmark complete.")
    print(f"  JSON:     {json_path}")
    print(f"  Markdown: {md_path}")
    for r in results:
        print(f"  {r['model_size_name']}: {r['tokens_per_second']:,.0f} tok/s, MFU={r['mfu']:.2%}")

    # ── Optional scaling experiment ───────────────────────────────
    if args.run_scaling:
        from losslab.scaling.runner import ScalingRunner

        logger.info("scaling_experiment_start")
        scaling_dir = output_dir / "scaling"
        runner = ScalingRunner(output_dir=scaling_dir)

        model_cfgs = [ModelConfig.for_scale(s) for s in model_sizes]
        scaling_results = runner.run_grid(
            experiment_type="scale_n",
            model_configs=model_cfgs,
            token_budgets=[50_000],
            peak_flops=args.peak_flops,
        )

        # Generate scaling report
        from losslab.scaling.report import generate_report
        report_text = generate_report(scaling_dir)
        print(f"\n  Scaling report: {scaling_dir / 'scaling_report.md'}")


if __name__ == "__main__":
    main()
