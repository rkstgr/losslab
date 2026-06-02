from __future__ import annotations

import pytest

from losslab.tokenizer.hf_tokenizer import HFTokenizer


def _write_tokenizer(path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_cls = tokenizers.Tokenizer
    bpe_cls = pytest.importorskip("tokenizers.models").BPE
    trainer_cls = pytest.importorskip("tokenizers.trainers").BpeTrainer
    whitespace_cls = pytest.importorskip("tokenizers.pre_tokenizers").Whitespace

    tokenizer = tokenizer_cls(bpe_cls(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = whitespace_cls()
    trainer = trainer_cls(
        vocab_size=16,
        special_tokens=["<|unk|>", "<|bos|>", "<|eos|>", "<|pad|>"],
    )
    tokenizer.train_from_iterator(["hello world", "hello losslab"], trainer=trainer)
    tokenizer.save(str(path))


def test_hf_tokenizer_loads_and_exposes_specials(tmp_path):
    path = tmp_path / "tokenizer.json"
    _write_tokenizer(path)

    tokenizer = HFTokenizer(path)
    assert tokenizer.vocab_size <= 16
    assert tokenizer.bos_id >= 0
    assert tokenizer.eos_id >= 0
    assert tokenizer.pad_id >= 0


def test_hf_tokenizer_encode_batch_ids_below_vocab(tmp_path):
    path = tmp_path / "tokenizer.json"
    _write_tokenizer(path)
    tokenizer = HFTokenizer(path)

    ids, mask = tokenizer.encode_batch(["hello world"], max_length=8, add_bos=True)
    assert ids.shape == (1, 8)
    assert mask.shape == (1, 8)
    assert int(ids.max()) < tokenizer.vocab_size


def test_hf_tokenizer_missing_special_raises(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_cls = tokenizers.Tokenizer
    bpe_cls = pytest.importorskip("tokenizers.models").BPE
    trainer_cls = pytest.importorskip("tokenizers.trainers").BpeTrainer

    path = tmp_path / "tokenizer.json"
    tokenizer = tokenizer_cls(bpe_cls(unk_token="<|unk|>"))
    tokenizer.train_from_iterator(["hello"], trainer=trainer_cls(vocab_size=8))
    tokenizer.save(str(path))

    with pytest.raises(ValueError, match="missing required token"):
        HFTokenizer(path)
