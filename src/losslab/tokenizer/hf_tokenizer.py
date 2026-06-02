"""Hugging Face tokenizers JSON wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from losslab.tokenizer.base import BaseTokenizer


class HFTokenizer(BaseTokenizer):
    """Tokenizer backed by a local Hugging Face ``tokenizer.json`` file."""

    SPECIAL_TOKENS = {
        "bos": "<|bos|>",
        "eos": "<|eos|>",
        "pad": "<|pad|>",
    }

    def __init__(self, path: str | Path) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ImportError("tokenizers is required to load tokenizer.json files") from e

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        self._tokenizer = Tokenizer.from_file(str(self.path))
        self._vocab_size = int(self._tokenizer.get_vocab_size())
        self._bos_id = self._require_token_id(self.SPECIAL_TOKENS["bos"])
        self._eos_id = self._require_token_id(self.SPECIAL_TOKENS["eos"])
        self._pad_id = self._require_token_id(self.SPECIAL_TOKENS["pad"])

    @classmethod
    def from_file(cls, path: str | Path) -> HFTokenizer:
        return cls(path)

    def _require_token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"tokenizer {self.path} is missing required token {token!r}")
        return int(token_id)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def pad_id(self) -> int:
        return self._pad_id

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._tokenizer.encode(text).ids
        if add_bos:
            ids = [self._bos_id, *ids]
        if add_eos:
            ids = [*ids, self._eos_id]
        return [int(i) for i in ids]

    def decode(self, ids: list[int] | np.ndarray, *, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()
        return self._tokenizer.decode(
            [int(i) for i in ids], skip_special_tokens=skip_special_tokens
        )
