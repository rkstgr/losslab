"""BOS-aligned fixed-window packing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IGNORE_INDEX = -100


@dataclass(frozen=True)
class PackedWindow:
    input_ids: np.ndarray
    labels: np.ndarray
    attention_mask: np.ndarray
    doc_ids: np.ndarray


def _build_doc_aware_causal_mask(doc_ids: np.ndarray) -> np.ndarray:
    doc_ids = np.asarray(doc_ids)
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    causal = np.tril(np.ones((len(doc_ids), len(doc_ids)), dtype=bool))
    valid = doc_ids[:, None] >= 0
    return same_doc & causal & valid


def _make_window(tokens: np.ndarray, doc_ids: np.ndarray, eos_id: int | None = None) -> PackedWindow:
    labels = np.empty_like(tokens)
    labels[:-1] = tokens[1:]
    labels[-1] = IGNORE_INDEX
    if eos_id is not None:
        labels[tokens == eos_id] = IGNORE_INDEX
    return PackedWindow(
        input_ids=tokens.astype(np.int32),
        labels=labels.astype(np.int32),
        attention_mask=_build_doc_aware_causal_mask(doc_ids),
        doc_ids=doc_ids.astype(np.int32),
    )


def pack_documents(
    documents: list[list[int]],
    *,
    seq_len: int,
    bos_id: int,
    eos_id: int,
) -> list[PackedWindow]:
    """Pack tokenized documents into full windows with document-aware masks."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    flat: list[int] = []
    doc_ids: list[int] = []
    for doc_idx, doc in enumerate(documents):
        if not doc:
            continue
        wrapped = [bos_id, *doc, eos_id]
        flat.extend(wrapped)
        doc_ids.extend([doc_idx] * len(wrapped))

    if len(flat) < seq_len:
        return []

    windows: list[PackedWindow] = []
    for start in range(0, len(flat) - seq_len + 1, seq_len):
        tok = np.asarray(flat[start:start + seq_len], dtype=np.int32)
        did = np.asarray(doc_ids[start:start + seq_len], dtype=np.int32)
        windows.append(_make_window(tok, did, eos_id=eos_id))
    return windows


def pack_from_flat_tokens(tokens: np.ndarray, seq_len: int, bos_id: int) -> list[PackedWindow]:
    """Pack a flat token stream, treating each BOS token as a document boundary."""
    tokens = np.asarray(tokens, dtype=np.int32)
    if len(tokens) < seq_len:
        return []

    doc_ids = np.zeros(len(tokens), dtype=np.int32)
    current = -1
    for i, token in enumerate(tokens):
        if int(token) == bos_id or current < 0:
            current += 1
        doc_ids[i] = current

    windows: list[PackedWindow] = []
    for start in range(0, len(tokens) - seq_len + 1, seq_len):
        tok = tokens[start:start + seq_len]
        did = doc_ids[start:start + seq_len]
        windows.append(_make_window(tok, did))
    return windows
