#!/usr/bin/env python3
"""Cross-framework numerical parity check: PyTorch nanochat vs JAX losslab.

Run in two phases (different venvs), exchanging weights + reference logits
through a single ``.npz`` (default ``/tmp/losslab_parity.npz``).

    # phase 1 — nanochat venv (PyTorch), builds a tiny model with RANDOM weights
    /Users/erik.steiger/Dev/rkstgr/nanochat/.venv/bin/python scripts/parity_check.py dump

    # phase 2 — losslab pixi env (JAX), loads the same weights and compares
    pixi run -e cpu python scripts/parity_check.py check

All weights are randomized (not nanochat's init_weights, which zeros c_proj /
down_proj) so attention and MLP actually contribute to the output. CPU keeps
both frameworks in fp32, so parity should hold to ~1e-4.
"""

from __future__ import annotations

import argparse

import numpy as np

DEFAULT_NPZ = "/tmp/losslab_parity.npz"

# Tiny model that still exercises GQA + the SSSL sliding-window pattern
# (short window 128 < runtime T 256, so S layers genuinely mask).
CFG = dict(
    vocab_size=128,
    d_model=128,
    n_layer=4,
    n_head=4,
    n_kv_head=2,
    max_seq_len=512,
    window_pattern="SSSL",
    batch=2,
    seq=256,
    seed=0,
)


def dump(path: str) -> None:
    import torch

    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(CFG["seed"])
    gcfg = GPTConfig(
        sequence_len=CFG["max_seq_len"],
        vocab_size=CFG["vocab_size"],
        n_layer=CFG["n_layer"],
        n_head=CFG["n_head"],
        n_kv_head=CFG["n_kv_head"],
        n_embd=CFG["d_model"],
        window_pattern=CFG["window_pattern"],
    )
    model = GPT(gcfg, pad_vocab_size_to=CFG["vocab_size"])

    # Randomize every parameter so no path is trivially zero.
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in ("resid_lambdas",):
                val = 1.0 + 0.05 * torch.randn_like(p)
            elif name in ("x0_lambdas",):
                val = 0.05 * torch.randn_like(p)
            elif name in ("smear_lambda", "backout_lambda"):
                val = torch.full_like(p, 0.2)
            elif name == "transformer.wte.weight":
                val = torch.randn_like(p)  # normed downstream, scale is free
            else:
                val = 0.05 * torch.randn_like(p)
            p.copy_(val)
            out[name] = p.detach().float().cpu().numpy()

    g = torch.Generator().manual_seed(CFG["seed"] + 1)
    idx = torch.randint(0, CFG["vocab_size"], (CFG["batch"], CFG["seq"]), generator=g)
    with torch.no_grad():
        logits = model(idx)  # (B, T, vocab), fp32, softcapped

    out["__input_ids__"] = idx.cpu().numpy().astype(np.int64)
    out["__ref_logits__"] = logits.detach().float().cpu().numpy()
    np.savez(path, **out)
    print(f"dumped {len(out) - 2} param tensors + ref logits {logits.shape} -> {path}")


def check(path: str) -> None:
    import jax.numpy as jnp
    from flax import nnx

    from losslab.config import ModelConfig
    from losslab.core.device import setup_device

    setup_device("cpu")
    from losslab.model.transformer import TransformerLM

    data = dict(np.load(path, allow_pickle=False))
    input_ids = data.pop("__input_ids__")
    ref = data.pop("__ref_logits__")

    cfg = ModelConfig(
        vocab_size=CFG["vocab_size"],
        d_model=CFG["d_model"],
        n_layers=CFG["n_layer"],
        n_heads=CFG["n_head"],
        n_kv_heads=CFG["n_kv_head"],
        max_seq_len=CFG["max_seq_len"],
        window_pattern=CFG["window_pattern"],
        tie_embeddings=False,
    )
    model = TransformerLM(cfg, rngs=nnx.Rngs(params=0, dropout=1))

    def P(arr: np.ndarray) -> nnx.Param:
        return nnx.Param(jnp.asarray(arr))

    def T(arr: np.ndarray) -> nnx.Param:
        return nnx.Param(jnp.asarray(arr).T)

    model.embed.embed.embedding = P(data["transformer.wte.weight"])
    model.lm_head.kernel = T(data["lm_head.weight"])
    model.resid_lambdas = P(data["resid_lambdas"])
    model.x0_lambdas = P(data["x0_lambdas"])
    model.smear_gate.kernel = T(data["smear_gate.weight"])
    model.smear_lambda = P(np.asarray(data["smear_lambda"]).reshape(()))
    model.backout_lambda = P(np.asarray(data["backout_lambda"]).reshape(()))

    for i in range(CFG["n_layer"]):
        layer = model.layers[i]
        b = f"transformer.h.{i}"
        layer.attention.q_proj.kernel = T(data[f"{b}.attn.c_q.weight"])
        layer.attention.k_proj.kernel = T(data[f"{b}.attn.c_k.weight"])
        layer.attention.v_proj.kernel = T(data[f"{b}.attn.c_v.weight"])
        layer.attention.out_proj.kernel = T(data[f"{b}.attn.c_proj.weight"])
        layer.ffn.gate_proj.kernel = T(data[f"{b}.mlp.c_fc.weight"])
        layer.ffn.down_proj.kernel = T(data[f"{b}.mlp.c_proj.weight"])
        ve_gate_key = f"{b}.attn.ve_gate.weight"
        if ve_gate_key in data:
            layer.attention.ve_gate.kernel = T(data[ve_gate_key])
        ve_key = f"value_embeds.{i}.weight"
        if ve_key in data:
            model.value_embeds[str(i)].table = P(data[ve_key])

    logits, _ = model(jnp.asarray(input_ids), deterministic=True)
    got = np.asarray(logits)

    abs_err = np.abs(got - ref)
    denom = np.maximum(np.abs(ref), 1e-3)
    rel_err = abs_err / denom
    print(f"ref logits   : {ref.shape} range [{ref.min():.3f}, {ref.max():.3f}]")
    print(f"losslab logits: {got.shape} range [{got.min():.3f}, {got.max():.3f}]")
    print(f"max abs err  : {abs_err.max():.3e}")
    print(f"mean abs err : {abs_err.mean():.3e}")
    print(f"max rel err  : {rel_err.max():.3e}")
    ok = abs_err.max() < 1e-2 and abs_err.mean() < 1e-3
    print("PARITY: PASS" if ok else "PARITY: FAIL")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("dump", "check"):
        p = sub.add_parser(name)
        p.add_argument("--path", default=DEFAULT_NPZ)
    args = parser.parse_args()
    (dump if args.mode == "dump" else check)(args.path)


if __name__ == "__main__":
    main()
