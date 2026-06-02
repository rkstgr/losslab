.PHONY: help install-cpu install-cuda12 devices lint format typecheck test test-unit test-integration bench-cpu bench-cuda12 train-cpu train-cuda12 docker docker-gpu clean

PIXI := pixi

help:  ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install-cpu:  ## Install the Pixi CPU environment
	$(PIXI) install -e cpu

install-cuda12:  ## Install the Pixi CUDA 12 environment
	$(PIXI) install -e cuda12

devices:  ## Print visible JAX devices in the CPU environment
	$(PIXI) run -e cpu devices

lint:  ## Run linter
	$(PIXI) run lint

format:  ## Format code
	$(PIXI) run format

typecheck:  ## Run type checker
	$(PIXI) run typecheck

test:  ## Run all tests
	$(PIXI) run test

test-unit:  ## Run unit tests only
	$(PIXI) run test-unit

test-integration:  ## Run integration tests
	$(PIXI) run test-integration

bench-cpu:  ## Run the nano CPU benchmark
	$(PIXI) run bench-nano-cpu

bench-cuda12:  ## Run the H100-oriented CUDA 12 benchmark
	$(PIXI) run bench-cuda12

train-cpu:  ## Train nano model on CPU synthetic data
	$(PIXI) run train-nano-cpu

train-cuda12:  ## Train nano model on CUDA 12 synthetic data
	$(PIXI) run train-nano-cuda12

docker:  ## Build Docker image
	docker build -f docker/Dockerfile -t losslab:latest .

docker-gpu:  ## Build GPU Docker image
	docker build -f docker/Dockerfile.gpu -t losslab:gpu .

clean:  ## Clean build artifacts
	rm -rf outputs/ checkpoints/ results/ .mypy_cache/ .ruff_cache/ dist/ *.egg-info/ .pytest_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
