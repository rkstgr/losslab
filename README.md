# losslab

`losslab` is a small JAX/Flax NNX lab for language-model training experiments. It starts from the spirit of [`nanochat`](https://github.com/karpathy/nanochat): keep the stack compact enough to understand and modify, but serious enough that loss curves, throughput, MFU, and memory numbers are worth trusting.

A clean place to implement and measure research-paper ideas.

## Shape

- **Environment:** Pixi, with named `cpu` and `cuda12` environments.
- **Framework:** JAX, Flax NNX, Optax, Orbax.
- **Baseline family:** `transformer`, a nanochat-derived decoder-only transformer.
- **Model scales:** `nano`, `100m`, `300m`, `1b`, `7b`.
- **Data:** HDF5 token arrays, synthetic smoke data, and ClimbMix HF parquet shards.
- **Metrics:** validation loss/BPB, tokens/sec, MFU, peak memory, compile/setup time.
- **Reference repos:** MaxText and Marin for JAX; TorchTitan, Megatron-LM, LLM Foundry, and LitGPT for PyTorch.

## Install

```bash
cd ~/Dev/rkstgr/losslab
pixi install -e cpu
pixi run -e cpu devices
```

For CUDA 12 hosts:

```bash
pixi install -e cuda12
pixi run -e cuda12 devices
```

## Quick Start

CPU smoke test:

```bash
pixi run train-nano-cpu
```

CUDA smoke test:

```bash
pixi run train-nano-cuda12
```

TinyShakespeare char-level run:

```bash
mkdir -p data
curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
pixi run -e cpu python scripts/preprocess_shakespeare.py
pixi run -e cpu python scripts/train.py \
  --model-size nano \
  --data-path data/shakespeare_char.h5 \
  --total-steps 2000 \
  --learning-rate 3e-3 \
  --eval-every 500
```

## ClimbMix Baseline

Plan a run without downloading shards or building a model:

```bash
pixi run -e cuda12 python scripts/train.py \
  --config configs/transformer_1b_climbmix.yaml \
  --dry-run
```

Train with explicit CLI args:

```bash
pixi run -e cuda12 python scripts/train.py \
  --arch transformer \
  --model-size 300m \
  --dataset hf:karpathy/climbmix-400b-shuffle \
  --seq-length 2048 \
  --batch-size 8 \
  --total-batch-tokens 524288 \
  --tokenizer-path data/tokenizers/climbmix/tokenizer.json \
  --dataset-num-shards 170 \
  --device gpu \
  --dtype bfloat16 \
  --optimizer adamw \
  --total-steps 10000 \
  --eval-every 250 \
  --log-every 10 \
  --wandb
```

Train a local 32k tokenizer from ClimbMix shards:

```bash
pixi run -e cpu python scripts/tok_train.py \
  --hf-dataset hf:karpathy/climbmix-400b-shuffle \
  --dataset-num-shards 8 \
  --vocab_size 32768 \
  --output_dir data/tokenizers/climbmix
```

`--dataset-num-shards` downloads train shards `0..N-1`; validation is pinned to `shard_06542.parquet`.

## Roadmap

- Add local run artifacts later: `config.resolved.yaml`, `metrics.jsonl`, `summary.json`, and checkpoints in a self-contained run directory.
- Add comparison tooling later for loss curves, validation metrics, tokens/sec, MFU, parameters, FLOPs, and token budgets across runs.

## Model Presets

Public benchmark names are target scale buckets, not upstream implementation names:

| Scale | Purpose |
| --- | --- |
| `nano` | Local iteration, CI, trainer correctness. |
| `100m` | First real loss-parity anchor. |
| `300m` | Main research iteration scale on H100. |
| `1b` | 8xH100 throughput and distributed-training baseline. |
| `7b` | Systems/sharding benchmark after smaller scales are trusted. |

Run the local benchmark:

```bash
pixi run bench-nano-cpu
```

Run an H100 CUDA 12 benchmark:

```bash
pixi run bench-cuda12
```

Every report must record the exact parameter count. The scale label (`300m`) is the comparison bucket; the concrete shape (`d1024_l24`, upstream nanochat depth, etc.) is implementation-specific metadata.

## Docs

- [docs/benchmarking.md](docs/benchmarking.md) defines the scale-based benchmark protocol.
- [docs/parity-experiment.md](docs/parity-experiment.md) defines the LossLab vs PyTorch nanochat comparison.
- [docs/nanochat-lineage.md](docs/nanochat-lineage.md) explains what came from nanochat and what is expected to change.
- [docs/reference-repos.md](docs/reference-repos.md) lists repos to consult when we need heavier infrastructure.
- [docs/scaling-laws.md](docs/scaling-laws.md) keeps the scaling-law notes out of the README.

## Development

```bash
pixi run test-unit
pixi run lint
pixi run typecheck
```

Some tests still need cleanup before this is the source of truth for expensive experiments. Treat `nano` as the fast correctness loop, then promote only verified configs to `100m+`.

## License

MIT.
