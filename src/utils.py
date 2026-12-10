from pathlib import Path


def resolve_csv_file(path: str) -> Path:
    csv_path = Path(path)

    if not csv_path.is_file():
        raise ValueError(f"'{path}' no existe o no es un archivo")

    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"'{path}' no es un archivo CSV")

    return csv_path
