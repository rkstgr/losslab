# Reference Repos

These repos are references, not dependencies. Borrow ideas only when the simple LossLab version has a measured problem.

## JAX

| Repo | Why It Matters |
| --- | --- |
| [MaxText](https://github.com/google/maxtext) | TPU-first large-model training, sharding, checkpointing, performance recipes. |
| [Marin](https://github.com/marin-community/marin) | JAX research pipeline patterns, data mixtures, experiment orchestration. |

## PyTorch

| Repo | Why It Matters |
| --- | --- |
| [nanochat](https://github.com/karpathy/nanochat) | Starting reference for compact end-to-end LLM training and baseline comparison. |
| [TorchTitan](https://github.com/pytorch/torchtitan) | Modern PyTorch distributed training patterns. |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | High-performance large-scale transformer training. |
| [LLM Foundry](https://github.com/mosaicml/llm-foundry) | Practical training/evaluation workflows and Composer-era recipes. |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Clean PyTorch implementation patterns and approachable model recipes. |

## Rule Of Thumb

- Use LossLab for fast research iteration.
- Use MaxText/Marin when TPU or JAX sharding details become the bottleneck.
- Use TorchTitan/Megatron-LM/LLM Foundry when the question is PyTorch systems performance.
- Use LitGPT when the question is clean PyTorch model or fine-tuning ergonomics.
