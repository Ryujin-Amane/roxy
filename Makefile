.PHONY: help venv install install-dev run fmt lint test test-fast cover docker-build docker-run clean health

PY ?= python3.11
VENV := .venv
BIN := $(VENV)/bin

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

venv: ## Create the virtualenv
	$(PY) -m venv $(VENV)

install: ## Install runtime dependencies
	$(BIN)/pip install --upgrade pip && $(BIN)/pip install -r requirements.txt

install-dev: ## Install runtime + dev dependencies
	$(BIN)/pip install --upgrade pip && $(BIN)/pip install -r requirements-dev.txt

run: ## Run the bot locally (needs .env)
	$(BIN)/python -m roxy

fmt: ## Auto-format and auto-fix
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

lint: ## Lint
	$(BIN)/ruff check src tests

test: ## Run the test suite
	$(BIN)/pytest -q

cover: ## Run tests with coverage
	$(BIN)/pytest -q --cov=roxy --cov-report=term-missing

health: ## Hit the local health endpoint
	curl -fsS http://localhost:$${PORT:-8080}/healthz && echo

docker-build: ## Build the container image
	docker build -f docker/Dockerfile -t roxy:latest .

docker-run: ## Run the container
	docker run --rm --env-file .env -p 8080:8080 roxy:latest

clean: ## Remove caches and build artefacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
