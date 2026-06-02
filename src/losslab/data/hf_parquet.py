"""Hugging Face parquet shard helpers for ClimbMix-style datasets."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import structlog

from losslab.data.dataset import IGNORE_INDEX
from losslab.tokenizer.base import BaseTokenizer

logger = structlog.get_logger()

CLIMBMIX_REPO = "karpathy/climbmix-400b-shuffle"
CLIMBMIX_BASE_URL = f"https://huggingface.co/datasets/{CLIMBMIX_REPO}/resolve/main"
CLIMBMIX_MAX_SHARD = 6542
CLIMBMIX_VAL_SHARD = CLIMBMIX_MAX_SHARD
CLIMBMIX_EST_TOKENS_PER_SHARD = 30_000_000


@dataclass(frozen=True)
class ShardPlan:
    repo_id: str
    cache_dir: Path
    train_indices: list[int]
    val_index: int

    @property
    def all_indices(self) -> list[int]:
        return [*self.train_indices, self.val_index]

    @property
    def train_paths(self) -> list[Path]:
        return [self.cache_dir / shard_filename(i) for i in self.train_indices]

    @property
    def val_path(self) -> Path:
        return self.cache_dir / shard_filename(self.val_index)

    @property
    def all_paths(self) -> list[Path]:
        return [*self.train_paths, self.val_path]


def shard_filename(index: int) -> str:
    if index < 0:
        raise ValueError("shard index must be non-negative")
    return f"shard_{index:05d}.parquet"


def repo_cache_dir(cache_root: str | Path, repo_id: str) -> Path:
    return Path(cache_root) / repo_id.replace("/", "--")


def build_climbmix_shard_plan(
    *,
    num_train_shards: int,
    cache_root: str | Path = "data/hf",
    repo_id: str = CLIMBMIX_REPO,
) -> ShardPlan:
    if repo_id != CLIMBMIX_REPO:
        raise ValueError(f"V1 only supports {CLIMBMIX_REPO!r}, got {repo_id!r}")
    if num_train_shards <= 0:
        raise ValueError("num_train_shards must be positive")
    if num_train_shards > CLIMBMIX_MAX_SHARD:
        raise ValueError(f"num_train_shards must be <= {CLIMBMIX_MAX_SHARD}")
    return ShardPlan(
        repo_id=repo_id,
        cache_dir=repo_cache_dir(cache_root, repo_id),
        train_indices=list(range(num_train_shards)),
        val_index=CLIMBMIX_VAL_SHARD,
    )


def estimate_train_shards_needed(total_training_tokens: int, *, safety_factor: float = 1.1) -> int:
    if total_training_tokens <= 0:
        raise ValueError("total_training_tokens must be positive")
    needed = int(np.ceil(total_training_tokens * safety_factor / CLIMBMIX_EST_TOKENS_PER_SHARD))
    return max(1, min(needed, CLIMBMIX_MAX_SHARD))


def download_shard(
    index: int, output_dir: str | Path, *, base_url: str = CLIMBMIX_BASE_URL
) -> bool:
    """Download one shard if missing.

    Returns ``True`` when a file was downloaded and ``False`` when it already existed.
    """
    import requests

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    filename = shard_filename(index)
    path = output / filename
    if path.exists():
        logger.info("hf_shard_exists", path=str(path))
        return False

    url = f"{base_url}/{filename}"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            logger.info("hf_shard_download_start", url=url, path=str(path), attempt=attempt)
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp_path.replace(path)
            logger.info("hf_shard_downloaded", path=str(path))
            return True
        except (OSError, requests.RequestException) as e:
            for partial in (tmp_path, path):
                if partial.exists():
                    partial.unlink()
            if attempt >= max_attempts:
                raise RuntimeError(f"failed to download {url}") from e
            time.sleep(2**attempt)
    return False


def ensure_shards(plan: ShardPlan) -> None:
    for index in plan.all_indices:
        download_shard(index, plan.cache_dir)


def iter_parquet_text_batches(
    paths: list[str | Path],
    *,
    tokenizer_batch_size: int = 128,
) -> Iterator[list[str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("pyarrow is required for HF parquet datasets") from e

    for path_like in paths:
        path = Path(path_like)
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            row_group = pf.read_row_group(rg_idx, columns=["text"])
            texts = row_group.column("text").to_pylist()
            for start in range(0, len(texts), tokenizer_batch_size):
                yield [str(text) for text in texts[start : start + tokenizer_batch_size]]


def build_hf_parquet_dataloader(
    paths: list[str | Path],
    tokenizer: BaseTokenizer,
    *,
    batch_size: int,
    seq_len: int,
    tokenizer_batch_size: int = 128,
) -> Iterator[dict[str, jnp.ndarray]]:
    """Build an infinite fixed-window LM dataloader over parquet text shards."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    row_len = seq_len + 1
    text_batches = iter_parquet_text_batches(paths, tokenizer_batch_size=tokenizer_batch_size)
    token_buffer: list[int] = []

    while True:
        while len(token_buffer) < batch_size * row_len:
            try:
                texts = next(text_batches)
            except StopIteration:
                text_batches = iter_parquet_text_batches(
                    paths, tokenizer_batch_size=tokenizer_batch_size
                )
                texts = next(text_batches)
            for text in texts:
                token_buffer.extend(tokenizer.encode(text, add_bos=True, add_eos=True))

        rows = []
        for _ in range(batch_size):
            row = token_buffer[:row_len]
            del token_buffer[:row_len]
            rows.append(row)

        full = np.asarray(rows, dtype=np.int32)
        labels = np.asarray(full[:, 1:], dtype=np.int32)
        labels[:, -1] = IGNORE_INDEX
        yield {
            "input_ids": jnp.asarray(full[:, :-1]),
            "labels": jnp.asarray(labels),
            "attention_mask": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
        }
