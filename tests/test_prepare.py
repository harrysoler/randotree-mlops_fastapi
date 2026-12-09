import pytest

import pandas as pd

from constants import FOLD_COLUMN_NAME
import preparation

def test_split():
    input_df = pd.read_csv("./data/iris.csv")
    target_column = 'class'
    n_splits = 5

    result = preparation.split_data(input_df, target_column, n_splits)

    # does the fold column exists?
    assert FOLD_COLUMN_NAME in result

    # the number of n_splits and folds generated must be equal
    assert result[FOLD_COLUMN_NAME].nunique() == n_splits
