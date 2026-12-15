import pandas as pd

from pipeline.clean.clean_dataset import clean_text
from pipeline.config import ENRICH_TRAIN_FILE, ENRICH_VALIDATION_FILE
from pipeline.load.load_dataset import load_dataset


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


def prepare_validation(path: str = ENRICH_VALIDATION_FILE) -> pd.DataFrame:
    """Prepare the enrich validation file the same way as the training file."""
    return prepare_enrich(path)


if __name__ == "__main__":
    train = prepare_enrich()
    validation = prepare_validation()
    # print(train.sample(10, random_state=20))
    print(f"Training: {len(train)} rows (in memory, no file written)")
    print(train["label"].value_counts().to_string())
    print(f"\nValidation: {len(validation)} rows (in memory, no file written)")
    print(validation["label"].value_counts().to_string())
