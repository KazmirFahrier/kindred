.PHONY: install lint type test check pipeline eval judge benchmark clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

type:
	mypy

test:
	pytest

check: lint type test  ## the full CI gate, locally

pipeline:
	kindred pipeline

eval:
	kindred eval

judge:
	kindred judge

benchmark:
	kindred benchmark

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov *.egg-info warehouse lake
