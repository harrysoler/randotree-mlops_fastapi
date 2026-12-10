from sklearn.model_selection import StratifiedKFold

from constants import FOLD_COLUMN_NAME, RANDOM_STATE
from shared_types import ValidatedDataFrame

def split_data(input_df: ValidatedDataFrame, target_column: str, n_splits: int) -> ValidatedDataFrame:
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

