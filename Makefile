.PHONY: test lint check bench

test:
	uv run pytest

lint:
	uv run ruff check .

check: lint test

bench:
	uv run python -m whichvalue.bench
