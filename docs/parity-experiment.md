# Parity Experiment: LossLab vs PyTorch Nanochat

The first experiment is a controlled comparison between LossLab and original PyTorch nanochat.

## Question

Can the JAX implementation match the original PyTorch implementation on validation loss while reporting comparable throughput and MFU?

## Naming

Use LossLab scale IDs in reports:

- `nano`
- `100m`
- `300m`
- `1b`
- `7b`

Upstream nanochat depth names, for example `d12` or `d24`, are implementation metadata. They should appear in the run config and notes, but not as the primary benchmark name.

## Metrics

| Metric | Purpose |
| --- | --- |
| validation loss vs tokens | quality parity |
| training loss vs tokens | optimization behavior |
| tokens/sec | wall-clock throughput |
| MFU | hardware utilization normalized by model FLOPs |
| compile/setup time | JAX overhead accounting |
| peak memory | scale headroom |
| cost per billion tokens | practical run planning |

## Controls

Keep these fixed across both implementations:

- dataset shard
- tokenizer
- model size/depth
- sequence length
- global batch size
- optimizer
- LR schedule
- warmup
- dtype
- token budget
- seed where comparable

Start with AdamW. Muon should be a second experiment because optimizer implementation details can hide framework differences.

## Run Ladder

1. CPU synthetic smoke test.
2. `nano` 1xH100 synthetic smoke test.
3. `100m` 1xH100 real-data AdamW run.
4. `100m` 1xH100 PyTorch nanochat comparison.
5. `300m` 1xH100 and 8xH100 AdamW scale run.
6. `300m` Muon comparison once AdamW is clean.
7. `1b` 8xH100 scale run.
8. `7b` systems run after sharding/checkpointing is reliable.

## Acceptance Criteria

A run is useful only if it records:

- exact Git commit
- full CLI/config
- device model and count
- JAX/PyTorch/CUDA versions
- dataset identity and token count
- final and best validation loss
- steady-state tokens/sec after warmup
- MFU formula and peak FLOP assumption
- logs/artifacts saved outside the VM before shutdown

See [benchmarking.md](benchmarking.md) for the broader benchmark identity and reporting standard.
