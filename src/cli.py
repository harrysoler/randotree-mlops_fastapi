import pandas as pd
import typer
from returns.result import Failure, Success

from constants import INPUT_DATASET_PATH, KFOLD_N_SPLITS, TARGET_COLUMN_NAME
from input_validation import validate_input_data
from persistence import register_classifier_into_mlflow
from preparation import split_data
from training import train_random_forest
from utils import resolve_csv_file

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Iris prediction API console interface"""


@app.command()
def train(
    dataset_path: str = typer.Argument(
        INPUT_DATASET_PATH,
        help="Ruta del dataset de entrada.",
    ),
) -> None:
    try:
        csv_path = resolve_csv_file(dataset_path)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    df = pd.read_csv(csv_path)

    try:
        validation_result = validate_input_data(df)
    except KeyError:
        typer.echo(
            f"Error validando el dataset: falta la columna '{TARGET_COLUMN_NAME}'",
            err=True,
        )
        raise typer.Exit(code=1)

    match validation_result:
        case Success(valid_df):
            splitted_data = split_data(valid_df, TARGET_COLUMN_NAME, KFOLD_N_SPLITS)

            classifier = train_random_forest(splitted_data)
            run_id = register_classifier_into_mlflow(classifier)
            typer.echo(f"Succesfully trained RandomForestClassifier and registered with id {run_id}")
        case Failure(error):
            typer.echo(f"Error validando el dataset: {error}", err=True)
            raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
