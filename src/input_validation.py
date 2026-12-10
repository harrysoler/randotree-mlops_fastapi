from returns.result import Result, Success, safe
from returns.pipeline import is_successful
from pydantic import BaseModel
import pandas as pd

from pathlib import Path

from shared_types import ValidatedDataFrame, InvalidDataFrame
from constants import TARGET_COLUMN_NAME
from models import Plant

# helper class to trigger Pydantic validation
class InputDataFrameValidator(BaseModel):
    df_dict: list[Plant]

def validate_input_data(input_df: InvalidDataFrame) -> Result[ValidatedDataFrame, Exception]:
    result = input_df.copy()

    result = _amend_target_column_to_closest_values(result)

    # TODO: converting a (possibly big) dataset to a dictionary is not optimal
    input_dict = result.to_dict(orient='records')

    validation_result = _validate_by_schema(input_dict)

    if not is_successful(validation_result):
        return validation_result

    return Success(result)

def _amend_target_column_to_closest_values(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    # takes any matching substring
    result[TARGET_COLUMN_NAME] = result[TARGET_COLUMN_NAME].replace(
        {
            r'^.*setosa.*$': "setosa",
            r'^.*versicolor.*$': "versicolor",
            r'^.*virginica.*$': "virginica",
        },
        regex=True
    )

    return result

@safe
def _validate_by_schema(df_dict: dict):
    InputDataFrameValidator(df_dict=df_dict)
    
