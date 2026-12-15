from pipeline.load.load_dataset import load_dataset
from pipeline.config import NEGATIVEFILE, POSITIVEFILE, NEUTRALFILE


def prepare_datasets():
    """prepare_datasets: Convert each readed df to a labeled DataFrame of tweets"""
    df_neg, df_pos, df_net = [load_dataset(file).columns.to_frame(index=False, name="tweets") for file in [NEGATIVEFILE, POSITIVEFILE, NEUTRALFILE]]

    df_neg["target"], df_neg["label"] = 0, "negative"
    df_pos["target"], df_pos["label"] = 2, "positive"
    df_net["target"], df_net["label"] = 1, "neutral"

    return df_neg, df_pos, df_net



if __name__ == "__main__":
    l_neg, l_pos, l_net = prepare_datasets()
    print(f"Neg_LIST{l_neg}")
