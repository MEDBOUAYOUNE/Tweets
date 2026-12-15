from collections import Counter
import pandas as pd
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset


def duplicates_by_label(df: pd.DataFrame) -> None:
    """Print how many duplicate tweets (after the first copy) each label has."""
    dup_mask = df["tweets"].astype(str).duplicated(keep="first")
    print("=== Duplicate tweets by label ===")
    print(df[dup_mask]["label"].value_counts().to_string())


def dataset_info(df: pd.DataFrame, top_n: int = 10) -> None:
    """Print a summary of the tweet dataset: sizes, labels, lengths, duplicates and common words."""
    tweets = df["tweets"].astype(str)
    words = tweets.str.split()
    lengths = tweets.str.len()
    word_counts = words.str.len()

    print("=== Dataset overview ===")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Empty tweets: {(tweets.str.strip() == '').sum()}")
    print(f"Duplicate tweets: {tweets.duplicated().sum()}")

    print("\n=== Label distribution ===")
    counts = df["label"].value_counts()
    percent = (counts / len(df) * 100).round(2)
    print(pd.DataFrame({"count": counts, "percent": percent}).to_string())

    print("\n=== Tweet length (characters) ===")
    print(lengths.describe().round(2).to_string())

    print("\n=== Tweet length (words) ===")
    print(word_counts.describe().round(2).to_string())

    print(f"\n=== Top {top_n} words ===")
    vocab = Counter(word for tweet in words for word in tweet)
    print(f"Unique words: {len(vocab)}")
    for word, count in vocab.most_common(top_n):
        print(f"{word:<15} {count}")


if __name__ == "__main__":
    df = clean_dataset(concat_dataset())
    dataset_info(df)
    print()
    duplicates_by_label(df)
