from sklearn.model_selection import StratifiedKFold
from sklearn.datasets import load_iris
import pandas as pd

from typing import NewType

from constants import FOLD_COLUMN_NAME, RANDOM_STATE, INPUT_DATASET_PATH, SPLITTED_DATASET_PATH, KFOLD_N_SPLITS, TARGET_COLUMN_NAME

ValidatedDataFrame = NewType("ValidatedDataFrame", pd.DataFrame)

def split_data(input_df: ValidatedDataFrame, target_column: str, n_splits: int) -> pd.DataFrame:
    result = input_df.copy()

    # for tracking the fold of each row
    result[FOLD_COLUMN_NAME] = -1

    # shuffle dataset
    result = result.sample(frac=1).reset_index(drop=True)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    split_indexes = skf.split(result, result[target_column])

    for fold_index, (train_index, test_index) in enumerate(split_indexes):
        result.loc[test_index, FOLD_COLUMN_NAME] = fold_index

    return result

if __name__ == "__main__":
    df = pd.read_csv(INPUT_DATASET_PATH)

    df = split_data(df, TARGET_COLUMN_NAME, KFOLD_N_SPLITS)

    df.to_csv(SPLITTED_DATASET_PATH, index=False)

    print(df.info())
