import pandas as pd

from typing import NewType

InvalidDataFrame = NewType("ValidatedDataFrame", pd.DataFrame)
ValidatedDataFrame = NewType("ValidatedDataFrame", pd.DataFrame)
MLFlowRunId = NewType("MLFlowRunId", str)
