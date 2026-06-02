"""Data loading and preprocessing helpers for LossLab.

Submodules are imported lazily so lightweight registry imports do not require
HDF5/JAX dependencies to be installed yet.
"""

__all__ = [
    "DATASET_REGISTRY",
    "DatasetSpec",
    "IGNORE_INDEX",
    "TokenDataset",
    "build_dataloader",
    "get_dataset",
    "preprocess_and_tokenize",
    "build_climbmix_shard_plan",
    "build_hf_parquet_dataloader",
]


def __getattr__(name: str):
    if name in {"DATASET_REGISTRY", "DatasetSpec", "get_dataset"}:
        from losslab.data import registry
        return getattr(registry, name)
    if name in {"IGNORE_INDEX", "TokenDataset"}:
        from losslab.data import dataset
        return getattr(dataset, name)
    if name == "build_dataloader":
        from losslab.data.loader import build_dataloader
        return build_dataloader
    if name == "preprocess_and_tokenize":
        from losslab.data.preprocessing import preprocess_and_tokenize
        return preprocess_and_tokenize
    if name in {"build_climbmix_shard_plan", "build_hf_parquet_dataloader"}:
        from losslab.data import hf_parquet
        return getattr(hf_parquet, name)
    raise AttributeError(name)
