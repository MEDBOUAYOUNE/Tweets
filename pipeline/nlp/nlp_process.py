import pandas as pd
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.nlp.stemming import stem_dataset


def nlp_process(df: pd.DataFrame) -> pd.DataFrame:
    """Run the NLP steps on the cleaned 'tweets' column (currently: stemming)."""
    return stem_dataset(df)


if __name__ == "__main__":

    df = clean_dataset(concat_dataset())
    df_stemed = nlp_process(df)
    # print(df.sample(5, random_state=4))
    print(df_stemed.sample(5, random_state=4))
    print(f"\nTotal rows: {len(df_stemed)}")
