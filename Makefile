.PHONY: install test lint research report

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check .

research:
	python -m research.run_research --profile demo

report:
	python -m research.report_results
