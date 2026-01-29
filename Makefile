.PHONY: format check lint clean install test

PYTHON_FILES = utils
NOTEBOOKS = *.ipynb

format:
	@echo "Formatting Python files and notebooks with ruff."
	ruff check --select I --fix .
	uv run ruff format $(PYTHON_FILES) $(NOTEBOOKS)

check:
	@echo "Checking Python files and notebooks formatting (no changes)."
	uv run ruff format --check $(PYTHON_FILES) $(NOTEBOOKS)

lint:
	@echo "Linting Python files and notebooks."
	uv run ruff check $(PYTHON_FILES) $(NOTEBOOKS)

lint-fix:
	@echo "Linting Python files and notebooks with auto-fix."
	uv run ruff check --fix $(PYTHON_FILES) $(NOTEBOOKS)

clean:
	@echo "Cleaning notebook outputs."
	uv run jupyter nbconvert --clear-output --inplace **/*.ipynb
	@echo "Removing cache files."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
