import pandas as pd
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()


def lemmatize_text(text: str) -> str:
    """Lemmatize every word in the text (dictionary base form, WordNet)."""
    return " ".join(_lemmatizer.lemmatize(word) for word in text.split())


def lemmatize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tweets' column with its lemmatized text."""
    df = df.copy()
    df["tweets"] = df["tweets"].astype(str).apply(lemmatize_text)
    return df
