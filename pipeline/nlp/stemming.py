import pandas as pd
from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()


def stem_text(text: str) -> str:
    """Stem every word in the text with the Porter stemmer."""
    return " ".join(_stemmer.stem(word) for word in text.split())


def stem_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tweets' column with its stemmed text."""
    df = df.copy()
    df["tweets"] = df["tweets"].astype(str).apply(stem_text)
    return df
