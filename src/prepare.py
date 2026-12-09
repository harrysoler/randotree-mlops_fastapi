from sklearn.model_selection import StratifiedKFold
from sklearn.datasets import load_iris
import pandas as pd

from typing import NewType

INPUT_DATASET_PATH = "./data/iris.csv"
SPLITTED_DATASET_PATH = "./data/iris_stratified_kfolds.csv"

KFOLD_N_SPLITS = 5
RANDOM_STATE = 42

if __name__ == "__main__":
    df = pd.read_csv(INPUT_DATASET_PATH)

    # for tracking the fold of each row
    df['fold'] = -1

    # shuffle dataset
    df = df.sample(frac=1).reset_index(drop=True)

    skf = StratifiedKFold(
        n_splits=KFOLD_N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold, (train_index, test_index) in enumerate(skf.split(df, df['class'])):
        df.loc[test_index, 'fold'] = fold

    df.to_csv(SPLITTED_DATASET_PATH, index=False)

    print(df.info())
