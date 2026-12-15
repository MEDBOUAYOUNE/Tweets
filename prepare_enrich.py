import pandas as pd

from clean_dataset import clean_text
from config import ENRICH_TRAIN_FILE
from load_dataset import load_dataset


TARGETS = {"Negative": 0, "Neutral": 1, "Positive": 2}


def prepare_enrich(path: str = ENRICH_TRAIN_FILE) -> pd.DataFrame:
    """Load the enrich training file, keep relevant rows, clean the text and format it like the project data."""
    raw = load_dataset(
        path,
        header=None,
        names=["id", "entity", "sentiment", "text"],
        encoding="utf-8",
        encoding_errors="replace",
    )
    df = raw[raw["sentiment"].isin(TARGETS)].dropna(subset=["text"])
    df = pd.DataFrame(
        {
            "tweets": df["text"].astype(str).apply(clean_text),
            "target": df["sentiment"].map(TARGETS),
            "label": df["sentiment"].str.lower(),
        }
    )
    df = df[df["tweets"].str.strip() != ""]
    df = df.drop_duplicates(subset="tweets", keep="first")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = prepare_enrich()
    print(f"Prepared {len(df)} rows (in memory, no file written)")
    print(df["label"].value_counts().to_string())
