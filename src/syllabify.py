"""
Fongbe Syllabification and Tone Mapping Module.

Note:
The official 'syllabify.py' provided by Zindi will be placed in this module or imported
directly when the competition files unlock on Nov 20, 2026.

Example transformation from challenge description:
    "Un nɔ́ ɖu nǔ" -> "un nɔ1 ɖu nu3"
Where tones are mapped to numeric tokens (e.g. 1 = high, 3 = rising/contour)
and words are decomposed into tone-marked syllables.
"""

from __future__ import annotations

import unicodedata
import re

# Standard tone diacritic unicode codepoints
COMBINING_ACUTE = "\u0301"     # High tone (1)
COMBINING_GRAVE = "\u0300"     # Low tone (2)
COMBINING_CARON = "\u030c"     # Rising tone (3)
COMBINING_CIRCUMFLEX = "\u0302" # Falling tone (4)


def normalize_fongbe_text(text: str) -> str:
    """Standardizes Fongbe text encoding to NFD for diacritic handling and lowercase."""
    text = text.strip().lower()
    # Decompose unicode into base characters + combining marks
    text = unicodedata.normalize("NFD", text)
    return text


def placeholder_syllabify(text: str) -> str:
    """
    Temporary placeholder until official syllabify.py is released by Zindi.
    Converts known tone diacritics to numeric suffixes.
    """
    text = normalize_fongbe_text(text)
    # Replace common combining diacritics
    text = text.replace(COMBINING_ACUTE, "1")
    text = text.replace(COMBINING_GRAVE, "2")
    text = text.replace(COMBINING_CARON, "3")
    text = text.replace(COMBINING_CIRCUMFLEX, "4")

    # Re-normalize to NFC
    text = unicodedata.normalize("NFC", text)
    # Clean up whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def syllabify(text: str) -> str:
    """
    Wrapper for Fongbe syllabification.
    Will route to official Zindi syllabify function if present in data/raw.
    """
    try:
        from data.raw.syllabify import syllabify as official_syllabify
        return official_syllabify(text)
    except (ImportError, ModuleNotFoundError):
        return placeholder_syllabify(text)
