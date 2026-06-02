from __future__ import annotations

import json
import subprocess
import sys


def test_train_dry_run_hf_climbmix():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--dry-run",
            "--arch",
            "transformer",
            "--model-size",
            "nano",
            "--dataset",
            "hf:karpathy/climbmix-400b-shuffle",
            "--dataset-num-shards",
            "1",
            "--seq-length",
            "64",
            "--batch-size",
            "2",
            "--total-batch-tokens",
            "256",
            "--total-steps",
            "2",
            "--tokenizer-path",
            "data/tokenizers/climbmix/tokenizer.json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(result.stdout)
    assert summary["arch"] == "transformer"
    assert summary["gradient_accumulation_steps"] == 2
    assert summary["validation_shard"] == 6542
