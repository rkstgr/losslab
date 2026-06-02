# Nanochat Lineage

LossLab starts from the nanochat idea: keep the training stack small enough that one person can understand it, but serious enough that loss curves and hardware utilization mean something.

The initial code came from a JAX/Flax NNX port of nanochat. The old Git history was intentionally removed so this repo can evolve as its own project rather than as a fork.

## Inherited Architecture Ideas

The current model keeps the nanochat-inspired pieces that are useful research knobs:

- parameterless RMSNorm
- relu-squared MLP
- QK L2 normalization
- attention logit softcap
- value embeddings
- per-layer attention/FFN scalars
- Smear/Backout token mixing
- RoPE
- BOS-aligned packing where available
- AdamW and Muon optimizer paths

These are not sacred. The point of LossLab is to measure which pieces matter.

## What We Expect To Change

Near-term changes should focus on experiment hygiene:

- clean loss/MFU logging
- reproducible run configs
- scale-based benchmark names (`nano`, `100m`, `300m`, `1b`, `7b`)
- honest 1xH100 and 8xH100 baselines
- fixed gradient accumulation semantics
- simple artifact collection for remote GPU runs

Later changes can explore architecture and optimizer ideas once the baseline is trustworthy.
