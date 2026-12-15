from functools import lru_cache

import pandas as pd
from spellchecker import SpellChecker

_spell = SpellChecker()


@lru_cache(maxsize=None)
def correct_word(word: str) -> str:
    """Return the most likely spelling of an unknown word; known or non-alphabetic words are kept."""
    if len(word) < 3 or not word.isalpha() or word not in _spell.unknown([word]):
        return word
    return _spell.correction(word) or word


def correct_text(text: str) -> str:
    """Fix misspelled words in the text."""
    return " ".join(correct_word(word) for word in text.split())


def correct_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tweets' column with its spelling-corrected text."""
    df = df.copy()
    df["tweets"] = df["tweets"].astype(str).apply(correct_text)
    return df
