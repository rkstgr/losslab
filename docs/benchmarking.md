# Benchmarking

LossLab reports benchmarks by target model scale, not by implementation-specific names. This keeps comparisons readable while still preserving exact architecture metadata.

## Model Scale IDs

| Scale | Role | First useful question |
| --- | --- | --- |
| `nano` | Dev-only model for local iteration and CI. | Does the trainer run and do metrics/logging work? |
| `100m` | First real parity point. | Does LossLab match PyTorch nanochat loss behavior on one H100? |
| `300m` | Main research iteration size. | Do ideas improve loss-per-token or time-to-loss at a useful scale? |
| `1b` | Distributed throughput baseline. | Does 8xH100 training scale cleanly with honest MFU accounting? |
| `7b` | Systems benchmark. | Does the sharding/checkpointing stack hold up? |

The scale ID is a bucket. Every benchmark artifact must record:

- exact trainable parameter count
- exact architecture shape
- tokenizer and vocabulary size
- sequence length
- optimizer and schedule
- token budget
- hardware model/count
- framework versions
- Git commit

## Result Identity

Use run IDs that read left to right:

```text
<scale>-<family>-<stack>-<recipe>-<hardware>-<date>
```

Examples:

```text
100m-nanochat-jax-adamw-1xh100-20260602
300m-nanochat-jax-muon-8xh100-20260602
300m-nanochat-pytorch-muon-8xh100-20260602
```

Upstream depth names such as `d24` belong in the run metadata, not in the public LossLab scale name.

## Comparison Standard

For loss parity, match these before interpreting any framework difference:

- dataset shard order and tokenization
- model family and actual parameter count
- sequence length
- global token batch size
- optimizer parameter groups
- learning-rate schedule
- warmup/warmdown
- dtype and matmul precision
- number of trained tokens
- eval token count and evaluation cadence

Start with AdamW. Muon is a second pass because optimizer details can dominate the comparison.

## Practical Ladder

1. `nano` CPU synthetic smoke test.
2. `nano` CUDA synthetic smoke test.
3. `100m` one-H100 real-data AdamW run.
4. `100m` one-H100 PyTorch nanochat comparison.
5. `300m` one-H100 and 8xH100 throughput/MFU run.
6. `300m` research baseline with Muon.
7. `1b` 8xH100 scale run after distributed semantics are verified.
8. `7b` only after sharding, checkpoint restore, and memory accounting are reliable.

## MFU

MFU must be reported with the peak FLOP assumption used in the denominator. For H100, record whether the machine is SXM or PCIe and whether the number assumes dense BF16 tensor-core peak.

LossLab should log:

- raw tokens/sec
- FLOPs/token estimate
- peak FLOPs/device
- number of devices
- MFU percentage

This makes reports comparable even when the peak-FLOP assumption changes.
