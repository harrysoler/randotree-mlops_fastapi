import pytest

from returns.pipeline import is_successful
import pandas as pd

from input_validation import validate_input_data

def test_validation():
    input_df = pd.read_csv("./data/iris.csv")

    result = validate_input_data(input_df)

    assert is_successful(result) is True
