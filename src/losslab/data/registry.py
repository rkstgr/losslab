"""Dataset registry used by preprocessing scripts."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_path: str
    text_column: str
    split_map: dict[str, str]
    tokenizer: str
    description: str
    hf_name: str | None = None


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "shakespeare_char": DatasetSpec(
        name="shakespeare_char",
        hf_path="tiny_shakespeare",
        text_column="text",
        split_map={"train": "train"},
        tokenizer="char",
        description="Tiny Shakespeare character-level dataset.",
    ),
    "tinystories": DatasetSpec(
        name="tinystories",
        hf_path="roneneldan/TinyStories",
        text_column="text",
        split_map={"train": "train", "val": "validation"},
        tokenizer="bpe",
        description="TinyStories short synthetic stories dataset.",
    ),
    "openwebtext": DatasetSpec(
        name="openwebtext",
        hf_path="Skylion007/openwebtext",
        text_column="text",
        split_map={"train": "train"},
        tokenizer="bpe",
        description="OpenWebText web text corpus.",
    ),
    "smoltalk": DatasetSpec(
        name="smoltalk",
        hf_path="HuggingFaceTB/smoltalk",
        text_column="messages",
        split_map={"train": "train"},
        tokenizer="bpe",
        description="Small instruction/chat dataset.",
    ),
    "gsm8k": DatasetSpec(
        name="gsm8k",
        hf_path="openai/gsm8k",
        hf_name="main",
        text_column="question",
        split_map={"train": "train", "val": "test"},
        tokenizer="bpe",
        description="Grade-school math word problems.",
    ),
}


def get_dataset(name: str) -> DatasetSpec:
    key = name.lower()
    if key not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise KeyError(f"Unknown dataset '{name}'. Available: {available}")
    return DATASET_REGISTRY[key]
