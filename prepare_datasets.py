from load_dataset import load_dataset
from config import NEGATIVEFILE, POSITIVEFILE, NEUTRALFILE


def prepare_datasets():
    """prepare_datasets: Covert readed df to a DataFrame"""
    df_neg, df_pos, df_net = [load_dataset(file).columns.to_frame() for file in [NEGATIVEFILE, POSITIVEFILE, NEUTRALFILE]]

    return df_neg, df_pos, df_net



if __name__ == "__main__":
    l_neg, l_pos, l_net = prepare_datasets()
    print(f"Neg_LIST{l_neg}")