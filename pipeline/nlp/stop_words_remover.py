import pandas as pd
from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import NEGATE

STOP_WORDS = set(stopwords.words("english")) - set(NEGATE)


def remove_stop_words(tokens: list[str]) -> list[str]:
    """Remove English stopwords from a token list, keeping negations."""
    return [token for token in tokens if token not in STOP_WORDS]


def remove_stop_words_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tokens' column with its token list without stopwords."""
    df = df.copy()
    df["tokens"] = df["tokens"].apply(remove_stop_words)
    return df
