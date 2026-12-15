import re
import pandas as pd
from pipeline.config import EXTRA_SPACES_PATTERN, PUNCTUATION_PATTERN, UNWANTED_PATTERN, URL_PATTERN


def clean_text(text: str) -> str:
    """Remove URLs, emojis/unwanted (non-ASCII) characters, punctuation, lowercase, and fix spaces."""
    text = re.sub(URL_PATTERN, " ", text)
    text = re.sub(UNWANTED_PATTERN, " ", text)
    text = text.lower()
    text = re.sub(PUNCTUATION_PATTERN, "", text)
    text = re.sub(EXTRA_SPACES_PATTERN, " ", text).strip()
    return text


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 'tweets' column with its cleaned text."""
    df = df.copy()
    df["tweets"] = df["tweets"].astype(str).apply(clean_text)
    return df


if __name__ == "__main__":
    from pipeline.concat.concat_dataset import concat_dataset

    df = clean_dataset(concat_dataset())
    print(df.sample(5))
    print(f"\nTotal rows: {len(df)}")
