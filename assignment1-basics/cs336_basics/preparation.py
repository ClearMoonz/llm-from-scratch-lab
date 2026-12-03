"""Prepare token streams, optionally reusing a frozen BPE vocabulary."""

import json
from pathlib import Path

import numpy as np

from .tokenizer import Tokenizer, train_bpe
from .training import file_sha256


def prepare_data(train_text, valid_text, output, vocab_size=512, tokenizer_dir=None):
    output = Path(output)
    if (output / "metadata.json").exists():
        raise FileExistsError("Prepared data already exists; choose a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    specials = ["<|endoftext|>"]
    if tokenizer_dir is None:
        vocab, merges = train_bpe(train_text, vocab_size, specials)
        tokenizer = Tokenizer(vocab, merges, specials)
    else:
        source = Path(tokenizer_dir)
        tokenizer = Tokenizer.from_files(source / "vocab.json", source / "merges.json", specials)
    tokenizer.save(output / "vocab.json", output / "merges.json")
    dtype = np.dtype("uint16" if max(tokenizer.vocab) < 65536 else "uint32")
    metadata = {
        "vocab_size": max(tokenizer.vocab) + 1,
        "dtype": dtype.name,
        "special_tokens": tokenizer.special_tokens,
        "vocab_sha256": file_sha256(output / "vocab.json"),
        "merges_sha256": file_sha256(output / "merges.json"),
    }
    for name, source in (("train", train_text), ("valid", valid_text)):
        count = 0
        buffer = []
        with open(source, encoding="utf-8") as text, (output / f"{name}.bin").open("wb") as binary:
            for token in tokenizer.encode_iterable(text):
                buffer.append(token)
                if len(buffer) == 65536:
                    np.asarray(buffer, dtype=dtype).tofile(binary)
                    count += len(buffer)
                    buffer.clear()
            np.asarray(buffer, dtype=dtype).tofile(binary)
            count += len(buffer)
        metadata[f"{name}_tokens"] = count
        metadata[f"{name}_source_sha256"] = file_sha256(source)
        metadata[f"{name}_bin_sha256"] = file_sha256(output / f"{name}.bin")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
