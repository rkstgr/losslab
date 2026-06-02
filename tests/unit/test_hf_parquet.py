from __future__ import annotations

import pytest

from losslab.data.hf_parquet import (
    CLIMBMIX_VAL_SHARD,
    build_climbmix_shard_plan,
    download_shard,
    iter_parquet_text_batches,
    repo_cache_dir,
    shard_filename,
)


def test_shard_filename_format():
    assert shard_filename(0) == "shard_00000.parquet"
    assert shard_filename(6542) == "shard_06542.parquet"


def test_climbmix_plan_includes_train_and_pinned_val(tmp_path):
    plan = build_climbmix_shard_plan(num_train_shards=3, cache_root=tmp_path)
    assert plan.train_indices == [0, 1, 2]
    assert plan.val_index == CLIMBMIX_VAL_SHARD
    assert plan.all_indices == [0, 1, 2, CLIMBMIX_VAL_SHARD]
    assert plan.val_path.name == "shard_06542.parquet"


def test_repo_cache_dir_is_stable(tmp_path):
    assert repo_cache_dir(tmp_path, "karpathy/climbmix-400b-shuffle") == (
        tmp_path / "karpathy--climbmix-400b-shuffle"
    )


def test_download_shard_skips_existing_file(tmp_path):
    path = tmp_path / "shard_00000.parquet"
    path.write_bytes(b"already here")
    assert download_shard(0, tmp_path) is False
    assert path.read_bytes() == b"already here"


def test_iter_parquet_text_batches(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    table = pa.table({"text": ["alpha", "beta", "gamma"]})
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(table, path, row_group_size=2)

    batches = list(iter_parquet_text_batches([path], tokenizer_batch_size=2))
    assert batches == [["alpha", "beta"], ["gamma"]]
