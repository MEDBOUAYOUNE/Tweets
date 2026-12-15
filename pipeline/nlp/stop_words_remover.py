import pandas as pd
from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import NEGATE

STOP_WORDS = set(stopwords.words("english")) - set(NEGATE)


def remove_stop_words(text: str) -> str:
    """Remove English stopwords from the text, keeping negations."""
    return " ".join(word for word in text.split() if word not in STOP_WORDS)


def remove_stop_words_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tweets' column with its text without stopwords."""
    df = df.copy()
    df["tweets"] = df["tweets"].astype(str).apply(remove_stop_words)
    return df
