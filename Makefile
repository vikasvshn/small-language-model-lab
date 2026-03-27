.PHONY: setup run test clean lint benchmark finetune

setup:
	python -m pip install -r requirements.txt

run:
	python -m src.inference

test:
	python -m pytest tests/ -v

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

benchmark:
	python -m src.benchmark

finetune:
	python -m src.finetune

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache outputs/ benchmark_results/
