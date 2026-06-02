"""HDF5 token dataset with fixed-length training windows."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

IGNORE_INDEX = -100


class TokenDataset:
    """Dataset over a flat HDF5 ``tokens`` array.

    Each item returns ``input_ids`` of length ``seq_len`` and pre-shifted
    ``labels`` where ``labels[t]`` is the next token for ``input_ids[t]``.
    The final label is ``IGNORE_INDEX`` because there is no in-window target.
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        *,
        split: str = "train",
        val_fraction: float = 0.1,
        stride: int | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")

        with h5py.File(self.path, "r") as f:
            if "tokens" not in f:
                raise KeyError("HDF5 file must contain a 'tokens' dataset")
            self.tokens = np.asarray(f["tokens"][:], dtype=np.int32)

        self.seq_len = int(seq_len)
        self.stride = int(stride or seq_len)

        n = len(self.tokens)
        val_tokens = int(n * val_fraction)
        train_end = n - val_tokens
        if split == "train":
            self._start = 0
            self._end = train_end
        else:
            self._start = train_end
            self._end = n

        usable = max(0, self._end - self._start - self.seq_len)
        self._n_windows = usable // self.stride

    def __len__(self) -> int:
        return self._n_windows

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = self._start + idx * self.stride
        end = start + self.seq_len
        input_ids = np.asarray(self.tokens[start:end], dtype=np.int32)
        labels = np.empty_like(input_ids)
        labels[:-1] = input_ids[1:]
        labels[-1] = IGNORE_INDEX
        attention_mask = np.ones(self.seq_len, dtype=np.int32)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
