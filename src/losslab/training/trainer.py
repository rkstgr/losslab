"""Enterprise-grade training loop for TransformerLM."""

from __future__ import annotations

import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
import structlog
from flax import nnx

from losslab.config import ModelConfig, TrainingConfig
from losslab.evaluation.metrics import bits_per_byte
from losslab.model.param_count import compute_mfu, count_params, estimate_flops_per_token
from losslab.model.transformer import TransformerLM
from losslab.training.checkpoint import CheckpointManager
from losslab.training.loss import cross_entropy_loss
from losslab.training.optimizer import build_optimizer

logger = structlog.get_logger()

# Constants
DTYPE_MAP = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
}

ANSI = {
    "label": "\033[36m",
    "value": "\033[32m",
    "muted": "\033[2m",
    "reset": "\033[0m",
}


def _color(text: str, role: str) -> str:
    return f"{ANSI[role]}{text}{ANSI['reset']}"


def _metric(label: str, value: str) -> str:
    return f"{_color(label, 'label')}={_color(value, 'value')}"


def _metric_muted(label: str, value: str) -> str:
    return f"{_color(label, 'label')}={_color(value, 'muted')}"


class Trainer:
    """Enterprise-grade training loop for TransformerLM.

    Handles: training steps, gradient accumulation, evaluation,
    checkpointing, logging, throughput monitoring, and graceful interruption.
    """

    def __init__(
        self,
        model: TransformerLM,
        train_loader: Iterator[dict[str, jax.Array]],
        val_loader: Iterator[dict[str, jax.Array]] | None,
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.total_tokens_seen = 0
        self._interrupted = False

        # Build optimizer
        tx = build_optimizer(train_cfg)
        self.optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

        # Checkpoint manager
        self.ckpt_manager = CheckpointManager(
            train_cfg.checkpoint_dir,
            keep_last_n=train_cfg.keep_last_n,
        )

        # Resume from checkpoint if requested
        if train_cfg.resume_from:
            resume_path = Path(train_cfg.resume_from)
            if resume_path.exists():
                self.global_step = self.ckpt_manager.load(
                    resume_path, model, optimizer=self.optimizer
                )
                logger.info("resumed_from_checkpoint", step=self.global_step, path=str(resume_path))
            else:
                logger.warning("resume_path_not_found", path=str(resume_path))

        # Compute dtype
        self.compute_dtype = DTYPE_MAP.get(train_cfg.dtype, jnp.bfloat16)

        # Param counts and FLOP estimates
        self.param_counts = count_params(model)
        self.flops_per_token = estimate_flops_per_token(model_cfg)
        self._wandb_run = self._init_wandb()

        # Register signal handler for graceful shutdown
        signal.signal(signal.SIGINT, self._handle_interrupt)

        logger.info(
            "trainer_initialized",
            total_params=self.param_counts.get("total", 0),
            flops_per_token=self.flops_per_token,
            total_steps=train_cfg.total_steps,
            dtype=train_cfg.dtype,
        )

    def _init_wandb(self) -> Any | None:
        """Initialize a W&B run if enabled."""
        if not self.train_cfg.use_wandb or self.train_cfg.wandb_mode == "disabled":
            return None

        try:
            import wandb
        except ImportError:
            logger.warning("wandb_unavailable", note="Install wandb or disable W&B logging.")
            return None

        config = {
            "model": self.model_cfg.model_dump(mode="json"),
            "training": self.train_cfg.model_dump(mode="json"),
            "params": self.param_counts,
            "flops_per_token": self.flops_per_token,
            "devices": [str(d) for d in jax.devices()],
        }
        init_kwargs: dict[str, Any] = {
            "project": self.train_cfg.wandb_project,
            "name": self.train_cfg.wandb_run_name,
            "config": config,
            "tags": self.train_cfg.wandb_tags,
            "mode": self.train_cfg.wandb_mode,
        }
        if self.train_cfg.wandb_entity:
            init_kwargs["entity"] = self.train_cfg.wandb_entity

        run = wandb.init(**init_kwargs)
        logger.info(
            "wandb_initialized",
            project=self.train_cfg.wandb_project,
            run_name=self.train_cfg.wandb_run_name,
            mode=self.train_cfg.wandb_mode,
        )
        return run

    def _log_wandb(self, metrics: dict[str, float | int], step: int) -> None:
        """Log scalar metrics to W&B when a run is active."""
        if self._wandb_run is None:
            return
        self._wandb_run.log(metrics, step=step)

    def _handle_interrupt(self, _signum: int, _frame: Any) -> None:
        """Handle SIGINT by setting interrupt flag."""
        logger.warning("interrupt_received", step=self.global_step)
        self._interrupted = True

    @staticmethod
    @nnx.jit
    def _loss_and_grad_jit(
        model: TransformerLM,
        batch: dict[str, jax.Array],
    ) -> tuple[dict[str, jax.Array], Any]:
        """JIT-compiled loss/grad computation for one micro-batch."""

        def loss_fn(model: TransformerLM) -> tuple[jax.Array, dict[str, jax.Array]]:
            logits, _ = model(
                batch["input_ids"],
                deterministic=False,
            )
            # Data contract: batch["labels"][t] = target for logit[t] (pre-shifted).
            # TokenDataset:   labels = window[1:]  (shifted by 1 at load time)
            # PackedBatch:    labels[t] = next token or IGNORE_INDEX
            # Synthetic:      labels = ids_full[:, 1:] (see train.py)
            # So: logits[:, :-1, :] paired with labels[:, :-1] is correct.
            labels_src = batch["labels"] if "labels" in batch else batch["input_ids"]
            loss, metrics = cross_entropy_loss(
                logits=logits[:, :-1, :],
                labels=labels_src[:, :-1],
            )
            return loss, metrics

        (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        return {
            "loss": loss,
            "ce_loss": metrics["ce_loss"],
            "z_loss": metrics["z_loss"],
            "n_tokens": metrics["n_tokens"],
        }, grads

    @staticmethod
    @nnx.jit
    def _apply_grads_jit(
        model: TransformerLM,
        optimizer: nnx.Optimizer,
        grads: Any,
    ) -> jax.Array:
        """Apply accumulated gradients and return their global norm."""
        grad_norm = optax.global_norm(jax.tree.leaves(grads))
        optimizer.update(model, grads)
        return grad_norm

    @staticmethod
    @nnx.jit
    def _train_step_jit(
        model: TransformerLM,
        optimizer: nnx.Optimizer,
        batch: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        """JIT-compiled single-micro-batch training step."""
        metrics, grads = Trainer._loss_and_grad_jit(model, batch)
        grad_norm = Trainer._apply_grads_jit(model, optimizer, grads)
        return {
            **metrics,
            "grad_norm": grad_norm,
        }

    def train_step(self, batch: dict[str, jax.Array]) -> dict[str, float]:
        """Execute one training step and return metrics as Python floats."""
        if self.train_cfg.gradient_accumulation_steps <= 1:
            metrics = self._train_step_jit(self.model, self.optimizer, batch)
            return {k: float(v) for k, v in metrics.items()}

        metrics = self.train_micro_batches([batch])
        return {k: float(v) for k, v in metrics.items()}

    def train_micro_batches(self, batches: list[dict[str, jax.Array]]) -> dict[str, float]:
        """Apply one optimizer update from one or more micro-batches."""
        if not batches:
            raise ValueError("at least one micro-batch is required")

        accum_grads = None
        loss_num = 0.0
        ce_num = 0.0
        z_num = 0.0
        n_tokens = 0.0
        scale = 1.0 / len(batches)

        for batch in batches:
            metrics, grads = self._loss_and_grad_jit(self.model, batch)
            if accum_grads is None:
                accum_grads = jax.tree.map(lambda g: g * scale, grads)
            else:
                accum_grads = jax.tree.map(lambda a, g: a + g * scale, accum_grads, grads)

            micro_tokens = float(metrics["n_tokens"])
            loss_num += float(metrics["loss"]) * micro_tokens
            ce_num += float(metrics["ce_loss"]) * micro_tokens
            z_num += float(metrics["z_loss"]) * micro_tokens
            n_tokens += micro_tokens

        assert accum_grads is not None
        grad_norm = self._apply_grads_jit(self.model, self.optimizer, accum_grads)
        denom = max(n_tokens, 1.0)
        return {
            "loss": loss_num / denom,
            "ce_loss": ce_num / denom,
            "z_loss": z_num / denom,
            "n_tokens": n_tokens,
            "grad_norm": float(grad_norm),
        }

    def evaluate(self) -> dict[str, float]:
        """Run evaluation loop on val_loader."""
        if self.val_loader is None:
            return {}

        total_loss = 0.0
        total_tokens = 0.0
        n_batches = 0

        for batch in self.val_loader:
            logits, _ = self.model(batch["input_ids"], deterministic=True)
            labels_src = batch.get("labels", batch["input_ids"])
            loss, metrics = cross_entropy_loss(
                logits=logits[:, :-1, :],
                labels=labels_src[:, :-1],
            )
            total_loss += float(loss) * float(metrics["n_tokens"])
            total_tokens += float(metrics["n_tokens"])
            n_batches += 1
            if n_batches >= self.train_cfg.eval_steps:
                break

        if total_tokens == 0:
            return {"val_loss": float("inf"), "val_ppl": float("inf")}

        val_loss = total_loss / total_tokens
        val_ppl = min(float(jnp.exp(jnp.float32(val_loss))), 1e6)

        return {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "val_bpb": bits_per_byte(val_loss),
        }

    def train(self) -> dict[str, Any]:
        """Main training loop.

        Returns:
            Final metrics dict with training summary.
        """
        logger.info("training_start", total_steps=self.train_cfg.total_steps)

        start_time = time.time()
        step_start = time.time()

        for step in range(self.global_step, self.train_cfg.total_steps):
            if self._interrupted:
                logger.info("training_interrupted", step=step)
                self.ckpt_manager.save(
                    step, self.model, {"interrupted": True}, optimizer=self.optimizer
                )
                break

            self.global_step = step

            # Get micro-batches for this optimizer step.
            micro_batches = [
                next(self.train_loader) for _ in range(self.train_cfg.gradient_accumulation_steps)
            ]

            # Training step
            step_start = time.time()
            metrics = self.train_micro_batches(micro_batches)
            step_time = time.time() - step_start

            # Compute throughput
            tokens_in_step = int(metrics.get("n_tokens", 0))
            self.total_tokens_seen += tokens_in_step
            tokens_per_sec = tokens_in_step / max(step_time, 1e-6)
            mfu = None
            if self.train_cfg.peak_flops is not None:
                mfu = compute_mfu(tokens_per_sec, self.model_cfg, self.train_cfg.peak_flops)
            step_metrics = {
                "train/loss": metrics["loss"],
                "train/ce_loss": metrics["ce_loss"],
                "train/z_loss": metrics["z_loss"],
                "train/grad_norm": metrics["grad_norm"],
                "train/tokens_per_sec": tokens_per_sec,
                "train/step_time_ms": step_time * 1000,
                "train/n_tokens": tokens_in_step,
                "train/tokens_seen": self.total_tokens_seen,
            }
            if mfu is not None:
                step_metrics["train/mfu"] = mfu

            # Log metrics
            if step % self.train_cfg.log_every_steps == 0:
                loss_s = f"{metrics['loss']:>8.4f}"
                grad_norm_s = f"{metrics['grad_norm']:>8.4f}"
                tokens_per_sec_s = f"{tokens_per_sec:>10.0f}"
                step_time_ms_s = f"{step_time * 1000:>9.1f}"
                mfu_metric = (
                    _metric("mfu", f"{mfu * 100:>7.2f}%")
                    if mfu is not None
                    else _metric_muted("mfu", "    n/a")
                )
                logger.info(
                    "train_step "
                    f"{_metric('step', f'{step:>6d}')} "
                    f"{_metric('loss', loss_s)} "
                    f"{_metric('grad_norm', grad_norm_s)} "
                    f"{_metric('tok/sec', tokens_per_sec_s)} "
                    f"{mfu_metric} "
                    f"{_metric('dt_ms', step_time_ms_s)}"
                )
                self._log_wandb(step_metrics, step=step)

            # Evaluate
            if self.val_loader and step > 0 and step % self.train_cfg.eval_every_steps == 0:
                val_metrics = self.evaluate()
                val_loss_s = f"{val_metrics.get('val_loss', float('inf')):>8.4f}"
                val_ppl_s = f"{val_metrics.get('val_ppl', float('inf')):>10.4f}"
                val_bpb_s = f"{val_metrics.get('val_bpb', float('inf')):>8.4f}"
                logger.info(
                    "eval "
                    f"{_metric('step', f'{step:>6d}')} "
                    f"{_metric('val_loss', val_loss_s)} "
                    f"{_metric('val_ppl', val_ppl_s)} "
                    f"{_metric('val_bpb', val_bpb_s)}"
                )
                self._log_wandb(
                    {
                        "eval/loss": val_metrics.get("val_loss", float("inf")),
                        "eval/perplexity": val_metrics.get("val_ppl", float("inf")),
                        "eval/bpb": val_metrics.get("val_bpb", float("inf")),
                        "eval/best_loss": min(
                            self.best_val_loss,
                            val_metrics.get("val_loss", float("inf")),
                        ),
                        "train/tokens_seen": self.total_tokens_seen,
                    },
                    step=step,
                )

                if val_metrics.get("val_loss", float("inf")) < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]

            # Save checkpoint
            if step > 0 and step % self.train_cfg.save_every_steps == 0:
                self.ckpt_manager.save(step, self.model, metrics, optimizer=self.optimizer)

        # Final save
        total_time = time.time() - start_time
        final_metrics = {
            "final_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "total_time_seconds": total_time,
            "total_params": self.param_counts.get("total", 0),
        }
        self.ckpt_manager.save(
            self.global_step, self.model, final_metrics, optimizer=self.optimizer
        )

        if self._wandb_run is not None:
            self._wandb_run.summary.update(final_metrics)
            self._wandb_run.finish()

        logger.info("training_complete", **final_metrics)
        return final_metrics
