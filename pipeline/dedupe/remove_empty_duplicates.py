import pandas as pd

from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset


def remove_empty_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty tweets, then keep only the first copy of each duplicate tweet."""
    df = df[df["tweets"].astype(str).str.strip() != ""]
    df = df.drop_duplicates(subset="tweets", keep="first")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = clean_dataset(concat_dataset())
    updated = remove_empty_and_duplicates(df)
    print(f"Rows before: {len(df)}")
    print(f"Rows after:  {len(updated)}")
    print(f"Removed:     {len(df) - len(updated)}")
    print(updated["label"].value_counts().to_string())
