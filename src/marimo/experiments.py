import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from sklearn.model_selection import cross_val_score, ParameterGrid, GridSearchCV
    from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import load_iris
    import pandas as pd
    import marimo as mo
    import mlflow.sklearn
    import mlflow

    return (
        GridSearchCV,
        ParameterGrid,
        RandomForestClassifier,
        RepeatedStratifiedKFold,
        StratifiedKFold,
        cross_val_score,
        load_iris,
        mlflow,
        mo,
        pd,
    )


@app.cell
def _():
    MLFLOW_RUN_NAME="iris_random_forest"
    MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT="iris"

    CV_FOLDS = 5
    CV_REPEATS = 10
    RANDOM_STATE = 42
    PARAMETERS_GRID = {
        'n_estimators': [100, 200, 400],
        'max_depth': [3, 5, 10, None]
    }
    return (
        CV_FOLDS,
        CV_REPEATS,
        MLFLOW_EXPERIMENT,
        MLFLOW_RUN_NAME,
        MLFLOW_TRACKING_URI,
        PARAMETERS_GRID,
        RANDOM_STATE,
    )


@app.cell
def _(load_iris):
    iris = load_iris(as_frame=True)
    iris.frame
    return (iris,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We are going to use `StratifiedKFold` to achieve the best training with the little data of the iris dataset.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For historic purposes, I show the old way of finding the best parameters. Now I will only register the best run in MLFlow for using it in production (with FastAPI) but the others have no use for me.
    """)


@app.cell
def _(
    CV_FOLDS,
    PARAMETERS_GRID,
    ParameterGrid,
    RANDOM_STATE,
    RandomForestClassifier,
    StratifiedKFold,
    cross_val_score,
    iris,
    pd,
):
    results = []

    _cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for params in ParameterGrid(PARAMETERS_GRID):
        _classifier = RandomForestClassifier(
            **params,
            random_state=RANDOM_STATE
        )

        _scores = cross_val_score(
            estimator=_classifier, 
            X=iris.data, 
            y=iris.target, 
            cv=_cv,
            scoring='f1_macro'
        )

        results.append({
            'max_depth': params['max_depth'],
            'n_estimators': params['n_estimators'],
            'f1_macro': _scores.mean(),
        })

    print(f"best hyperparameters: {max(results, key=lambda result: result['f1_macro'])}")
    pd.DataFrame(results)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is a shorter way to find the best hyperparameters that I will use with MLFlow later.
    """)


@app.cell
def _(
    CV_FOLDS,
    GridSearchCV,
    PARAMETERS_GRID,
    RANDOM_STATE,
    RandomForestClassifier,
    StratifiedKFold,
    iris,
):
    _train_cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid=PARAMETERS_GRID,
        cv=_train_cv,
        scoring='f1_macro'
    )

    grid_search.fit(iris.data, iris.target)

    print(f"best hyperparameters: {grid_search.best_params_}")
    return (grid_search,)


@app.cell
def _(MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, mlflow):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


@app.cell
def _(
    CV_FOLDS,
    CV_REPEATS,
    MLFLOW_RUN_NAME,
    RANDOM_STATE,
    RepeatedStratifiedKFold,
    cross_val_score,
    grid_search,
    iris,
    mlflow,
):
    _test_cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS, 
        n_repeats=CV_REPEATS, 
        random_state=RANDOM_STATE
    )

    with mlflow.start_run(run_name=MLFLOW_RUN_NAME):
        _scores = cross_val_score(
            estimator=grid_search, 
            X=iris.data, 
            y=iris.target, 
            cv=_test_cv,
            scoring='f1_macro'
        )

        mlflow.log_params({
            **grid_search.best_params_,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "cv_repeats": CV_REPEATS
        })

        mlflow.log_metrics({
            'f1_macro': _scores.mean()
        })

        mlflow.sklearn.log_model(
            grid_search.best_estimator_, 
            "iris_random_forest_model", 
            serialization_format="cloudpickle"
        )

        print(f"f1_macro: {_scores.mean()}")


if __name__ == "__main__":
    app.run()
