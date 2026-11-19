"""
Tokenizer & Vocabulary Utilities for Fongbe Tonal ASR.

Builds and manages a character/syllable-level CTC vocabulary tailored
for Fongbe orthography, including specific characters (ɖ, ɛ, ɔ)
and numeric tone digits (1, 2, 3, 4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import unicodedata

# Core Fongbe alphabet characters (lowercase)
FONGBE_CHARACTERS = [
    # Basic latin
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    # Special Fongbe IPA / African reference characters
    "ɖ", "ɛ", "ɔ",
    # Tone digits (from syllabify normalization)
    "1", "2", "3", "4",
    # Common punctuation / digits
    "'", "-",
]


def build_fongbe_vocab(extra_chars: List[str] | None = None) -> Dict[str, int]:
    """
    Constructs a CTC-compatible vocabulary mapping for Fongbe.
    Special tokens conform to Wav2Vec2 / MMS conventions:
      <pad>: 0
      <s>: 1
      </s>: 2
      <unk>: 3
      |: word delimiter (space)
    """
    vocab: Dict[str, int] = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<unk>": 3,
        "|": 4,
    }

    all_chars = sorted(set(FONGBE_CHARACTERS + (extra_chars or [])))
    idx = len(vocab)
    for ch in all_chars:
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    return vocab


def save_vocab(vocab: Dict[str, int], path: Path | str) -> None:
    """Saves vocabulary dictionary to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: Path | str) -> Dict[str, int]:
    """Loads vocabulary dictionary from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_vocab_from_corpus(texts: List[str]) -> Dict[str, int]:
    """
    Extracts all unique characters from a collection of pre-syllabified
    training sentences to ensure complete coverage.
    """
    unique_chars = set()
    for text in texts:
        norm_text = unicodedata.normalize("NFC", text.lower())
        for ch in norm_text:
            if not ch.isspace():
                unique_chars.add(ch)

    return build_fongbe_vocab(list(unique_chars))
