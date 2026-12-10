# Iris MLOps Validation

A small MLOps pipeline for the Iris dataset: Pydantic input validation, stratified k-fold splitting, a RandomForest trained and registered in MLflow, and a FastAPI service for predictions.

## Running

Train and register the model with the CLI:

```bash
make train
```

Start the API once a model is registered:

```bash
make api
```

## Testing

Run the unit tests:

```bash
uv run pytest
```

Run the API requests with hurl, with the API running:

```bash
hurl --test api_requests.hurl
```
