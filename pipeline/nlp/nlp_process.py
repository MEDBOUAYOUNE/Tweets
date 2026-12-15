import pandas as pd
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.nlp.stemming import stem_dataset
from pipeline.nlp.lemmatizer import lemmatize_dataset
# from pipeline.nlp.misspellings import correct_dataset
from pipeline.nlp.tokenizer import tokenize_dataset
from pipeline.nlp.stop_words_remover import remove_stop_words_dataset


def nlp_process(df: pd.DataFrame) -> pd.DataFrame:
    """Run the NLP steps on the cleaned 'tweets' column: tokenize, remove stopwords, rejoin, stem."""
    df = tokenize_dataset(df)
    df = remove_stop_words_dataset(df)
    # df["tweets"] = df["tokens"].apply(" ".join)
    return stem_dataset(df)


if __name__ == "__main__":
    df = clean_dataset(concat_dataset())
    df_token = tokenize_dataset(df)
    df_swords = remove_stop_words_dataset(df_token)
    df_stemed = stem_dataset(df)
    df_lim = lemmatize_dataset(df)
    print("--------- BRUT------------")
    print(df.shape)
    print("--------- STEMED------------")
    print(df_stemed.shape)
    print("--------- Limmatized------------")
    print(df_lim.sample(5, random_state=42))
    print(f"\nTotal rows: {len(df_stemed)}")
