# Scaling Laws

LossLab keeps the inherited scaling-law tools, but they are not the first priority. The baseline must be trustworthy before power-law fits are useful.

## Current Tools

The repo includes utilities for:

- model-size sweeps (`scale_n`)
- data-budget sweeps (`scale_d`)
- compute-budget sweeps (`scale_c`)
- power-law fitting
- Chinchilla-style allocation estimates
- report generation

## Suggested Order

1. Validate `100m` against nanochat.
2. Validate MFU and token accounting.
3. Run a three-point `scale_n` sweep (`nano`, `100m`, `300m`).
4. Only then run broader scaling-law experiments.

## Example

```bash
pixi run -e cuda12 python scripts/run_scaling.py \
  --experiment scale_n \
  --max-steps 500
```

Treat early fits as debugging signals, not scientific conclusions.
