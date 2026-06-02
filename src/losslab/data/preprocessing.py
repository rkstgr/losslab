"""Text-to-token preprocessing helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _read_text_source(source: str | Path, max_samples: int | None = None) -> str:
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)
    if max_samples is None:
        return path.read_text()
    lines: list[str] = []
    with path.open() as f:
        for idx, line in enumerate(f):
            if idx >= max_samples:
                break
            lines.append(line)
    return "".join(lines)


def preprocess_and_tokenize(
    source: str | Path,
    tokenizer: Any,
    output_path: str | Path,
    *,
    max_samples: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Tokenize a text file and write an HDF5 file with a flat ``tokens`` array."""
    output = Path(output_path)
    if output.exists() and not force:
        with h5py.File(output, "r") as f:
            return {
                "n_tokens": int(len(f["tokens"])),
                "output_path": str(output),
                "n_documents": int(f.attrs.get("n_documents", 1)),
            }

    text = _read_text_source(source, max_samples=max_samples)
    token_ids = tokenizer.encode(text)
    if getattr(tokenizer, "eos_id", None) is not None:
        token_ids.append(int(tokenizer.eos_id))
    tokens = np.asarray(token_ids, dtype=np.int32)

    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as f:
        f.create_dataset("tokens", data=tokens, chunks=True, compression="gzip")
        f.attrs["n_tokens"] = len(tokens)
        f.attrs["n_documents"] = 1
        f.attrs["source"] = str(source)
        f.attrs["vocab_size"] = int(tokenizer.vocab_size)

    return {
        "n_tokens": int(len(tokens)),
        "n_documents": 1,
        "output_path": str(output),
    }
