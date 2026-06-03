# Hyperstack Experiments

This is the fast path for launching LossLab experiments from this machine onto a Hyperstack H100 VM.

The intended operator model is a small research-platform crew: keep local iteration simple, launch a fresh H100 only when an experiment is ready, ship the exact current checkout with `rsync`, run in `tmux`, and hibernate or delete the VM when the run is done.

## One-Time Setup

Create or choose these in Hyperstack:

- An environment in a region with H100 capacity. `CANADA-1` has `n3-H100x1`, `n3-H100x2`, `n3-H100x4`, `n3-H100x8`, and `n3-H100x8-NVLink`.
- An imported SSH key pair whose public key matches your local private key.
- A Hyperstack API key exported locally as `HYPERSTACK_API_KEY`.

```bash
export HYPERSTACK_API_KEY="..."
export WANDB_API_KEY="..." # optional; forwarded by default if set
```

## Launch

Run a smoke experiment on a single H100:

```bash
pixi run -e cpu python scripts/hyperstack_launch.py launch \
  --name losslab-smoke-001 \
  --environment YOUR_ENVIRONMENT \
  --key-name YOUR_HYPERSTACK_KEYPAIR_NAME \
  --ssh-key ~/.ssh/id_ed25519
```

Run the 1B ClimbMix config:

```bash
pixi run -e cpu python scripts/hyperstack_launch.py launch \
  --name losslab-1b-climbmix-001 \
  --environment YOUR_ENVIRONMENT \
  --key-name YOUR_HYPERSTACK_KEYPAIR_NAME \
  --ssh-key ~/.ssh/id_ed25519 \
  --flavor n3-H100x1 \
  --command 'pixi run -e cuda12 python scripts/train.py --config configs/transformer_1b_climbmix.yaml --wandb --hardware-label h100'
```

Use `--flavor n3-H100x8-NVLink` for the serious 8xH100 path once the single-GPU loop is trusted.

## What The Launcher Does

1. Creates a Hyperstack VM with `assign_floating_ip: true`, SSH ingress on port 22, CUDA Ubuntu image, and Pixi installed through cloud-init.
2. Polls the VM until it is `ACTIVE` and has a public floating IP.
3. Waits for SSH, then `rsync`s this checkout to `/home/ubuntu/losslab`.
4. Runs `pixi install -e cuda12`.
5. Starts the experiment inside a `tmux` session and writes logs under `runs/hyperstack/<session>/run.log`.

By default, local `WANDB_API_KEY`, `HF_TOKEN`, and `HUGGING_FACE_HUB_TOKEN` are forwarded if present. Add more with `--forward-env NAME`.

## Inspect And Stop

```bash
pixi run -e cpu python scripts/hyperstack_launch.py status VM_ID
pixi run -e cpu python scripts/hyperstack_launch.py hibernate VM_ID
pixi run -e cpu python scripts/hyperstack_launch.py delete VM_ID
```

Use hibernation for a configured VM you expect to resume. Use deletion for disposable runs.

## Benchmark Results (H100 PCIe, 2026-06-03)

Throughput/MFU vs the PyTorch reference (`rkstgr/nanochat`, `atlas-architecture` branch),
same model dims / batch / seq / MFU denominator. Run via
`scripts/benchmark_parity.py --device gpu --peak_flops 756e12`. Note `n3-H100x1` is
an **H100 PCIe** (dense bf16 peak ~756e12), not SXM (989e12).

| Model | Batch | losslab | nanochat (SDPA) | losslab vs nanochat |
|-------|-------|---------|-----------------|---------------------|
| 100m (286M) | 32 | 271,758 tok/s · 27.3% MFU | 285,184 tok/s · 28.7% | 0.95× |
| 300m (772M) | 8  | 105,704 tok/s · 31.8% MFU | 96,092 tok/s · 29.0% | 1.10× (faster) |

These numbers are **after** the cuDNN flash-attention fix. Before it, losslab was
~0.5× nanochat: the attention fast path selected `implementation=None` (XLA
materialized softmax) because `cudnn_dtypes` was a `set` and a numpy dtype hashes
differently from the `ml_dtypes` scalar type, so `q.dtype in {jnp.bfloat16}` was
silently False. Fixed by making it a tuple (compares by `==`). Confirm the fused
kernel is live by checking the compiled HLO contains `__cudnn$fmhaSoftmax`.

nanochat's FA3 Hopper kernel did not load here (`kernels` probe failed), so nanochat
ran on SDPA — it has additional headroom on its side too.

### Launcher caveat

`hyperstack_launch.py launch` creates the VM fine but its post-provision steps fail
on the CUDA 12.2 image: the remote `bash -lc '<cmd>'` arrives with args stripped
(`cloud-init: required: subcommand`, `mkdir: missing operand`). The VM itself is
healthy — drive sync/install/bench over **direct** `ssh ... '<cmd>'` (no `bash -lc`)
until the launcher is patched.

## Next Steps: Push Past nanochat

Ordered by expected impact. Sources: MaxText (`AI-Hypercomputer/maxtext`,
`src/maxtext/layers/attention_op.py`) and Levanter/marin
(`stanford-crfm/levanter`, `src/levanter/layers/attention.py`).

### Tested and rejected (H100 PCIe, 2026-06-03)

Items 1 and 2 below were A/B'd via env vars (`JAX_DEFAULT_MATMUL_PRECISION`,
`XLA_FLAGS`) against the committed baseline. On the clean 100m config (b32, fits
HBM, cuDNN flash) both **regressed** throughput; stacking them was worst. The 300m
b8 config was rematerialization-bound (41–46k tok/s noise band) and gave no usable
signal. Conclusion: **neither is baked in** — baseline is fastest on this hardware.

| Condition | 100m tok/s | 100m MFU |
|-----------|------------|----------|
| baseline (committed) | **299,445** | **30.09%** |
| `JAX_DEFAULT_MATMUL_PRECISION=bfloat16` | 266,607 | 26.79% |
| MaxText XLA_FLAGS recipe | 266,488 | 26.78% |
| both | 247,533 | 24.87% |

- ~~**`jax.default_matmul_precision("bfloat16")`**~~ — rejected. Linear layers
  already pass `dtype=COMPUTE_DTYPE` (bf16), so GEMM inputs/kernels are cast to bf16
  before the matmul; forcing precision only removed XLA's freedom and cost ~11%.
- ~~**MaxText XLA_FLAGS GPU recipe**~~ (`--xla_gpu_enable_latency_hiding_scheduler`,
  `--xla_gpu_enable_highest_priority_async_stream`,
  `--xla_gpu_enable_while_loop_double_buffering`, `--xla_gpu_enable_triton_gemm=false`)
  — rejected at single-GPU. These target multi-GPU comm overlap; here they cost ~11%.
  Revisit on the 8×H100-NVLink path where latency hiding matters.

Still untested (higher ceiling, larger change):

3. **Buffer donation** — `nnx.jit(..., donate_argnums=...)` for optimizer/param
   state to cut HBM traffic.
4. **Remat policy** — match nanochat's checkpoint granularity (MaxText uses
   `minimal_with_context`, checkpointing the attention "context" output) rather
   than full remat.
5. **Transformer Engine fused attention** — both MaxText and Levanter default to TE
   `DotProductAttention` on GPU (native GQA via `num_gqa_groups`, `float32_logits`).
   This is what drives their published MFU; the highest-ceiling but largest change.
6. **Sliding-window through the kernel** — windowed layers already pass
   `local_window_size`; verify the windowed (S) layers also lower to `__cudnn$fmha`
   and aren't silently materializing a mask.

Diagnostic: dump HLO with `jax.jit(step).lower(...).compile().as_text()` and grep
for `__cudnn$fmha`; count `__cublas$lt$matmul` and `convert` ops to spot stray
fp32 promotions.

## Security Notes

The default SSH rule allows `0.0.0.0/0` because it is the fastest first launch. Prefer narrowing it once you know your current public IP:

```bash
pixi run -e cpu python scripts/hyperstack_launch.py launch ... --ssh-cidr YOUR_PUBLIC_IP/32
```

Do not pass secrets in `--command`; export them locally and forward them by name.
