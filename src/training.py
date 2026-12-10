from sklearn.ensemble import RandomForestClassifier

from constants import (
    FOLD_COLUMN_NAME,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_N_ESTIMATORS,
    RANDOM_STATE,
    TARGET_COLUMN_NAME,
)
from shared_types import ValidatedDataFrame


def train_random_forest(df: ValidatedDataFrame) -> RandomForestClassifier:
    features = df.drop(columns=[TARGET_COLUMN_NAME])

    if FOLD_COLUMN_NAME in features.columns:
        features = features.drop(columns=[FOLD_COLUMN_NAME])

    target = df[TARGET_COLUMN_NAME]

    model = RandomForestClassifier(
        max_depth=RANDOM_FOREST_MAX_DEPTH,
        n_estimators=RANDOM_FOREST_N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )

    model.fit(features, target)

    return model
