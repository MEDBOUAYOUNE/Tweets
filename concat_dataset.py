import pandas as pd
from prepare_datasets import prepare_datasets


def concat_dataset() -> pd.DataFrame:
    """Concatenate the labeled class DataFrames from prepare_datasets."""
    return pd.concat(prepare_datasets(), ignore_index=True)


if __name__ == "__main__":
    df = label_dataset()
    print(df.head())
    print(f"\nTotal rows: {len(df)}")
    print(df["label"].value_counts())
