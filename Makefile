train:
	uv run src/cli.py train

api:
	uv run uvicorn api:app --reload
