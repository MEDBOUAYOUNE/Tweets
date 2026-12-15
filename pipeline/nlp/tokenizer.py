import pandas as pd
from nltk.tokenize import word_tokenize


def tokenize_text(text: str) -> list[str]:
    """Split the text into word tokens with NLTK's word_tokenize."""
    return word_tokenize(text)


def tokenize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'tokens' column with the tokens of the 'tweets' column."""
    df = df.copy()
    df["tokens"] = df["tweets"].astype(str).apply(tokenize_text)
    return df
