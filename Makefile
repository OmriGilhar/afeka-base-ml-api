# Variables
PYTHON := python3
PIP := $(PYTHON) -m pip
UVICORN := $(PYTHON) -m uvicorn
APP_MODULE := app.main:app
STRESS_SCRIPT := tests/stress_test.py
LOAD_TEST_SCRIPT := tests/load_test_visualized.py
COMPARE_SCRIPT := tests/compare_streaming.py

.PHONY: help install run clean venv stress load-test compare

help: ## Show this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

venv: ## Create a virtual environment
	$(PYTHON) -m venv .venv
	@echo "Virtual environment created. Run 'source .venv/bin/activate' to use it."

install: ## Install dependencies from requirements.txt
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

run: ## Run the FastAPI server with auto-reload
	$(UVICORN) $(APP_MODULE) --host 0.0.0.0 --port 8000 --reload

clean: ## Remove python artifacts and cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@echo "Cleanup complete."

stress: ## Run the interactive stress test and generate a report
	$(PYTHON) $(STRESS_SCRIPT)

load-test: ## Run the load test and generate a report
	$(PYTHON) $(LOAD_TEST_SCRIPT)

compare: ## Run streaming vs standard comparison test (interactive)
	$(PYTHON) $(COMPARE_SCRIPT)

setup: venv install ## Full setup: create venv and install dependencies
	@echo "Setup finished successfully."