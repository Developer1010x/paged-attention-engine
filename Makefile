UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PORT ?= 8000
IMAGE ?= paged-attention-engine:dev

.PHONY: setup test test-fast lint bench serve serve-demo docker-build docker-run clean

setup:            ## install runtime + dev dependencies into .venv
	$(UV) sync

test:             ## full test suite (downloads GPT-2 weights on first run)
	$(UV) run pytest -q

test-fast:        ## everything except the Hugging Face parity tests (what CI's first job runs)
	$(UV) run pytest -q -m "not hf"

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

bench:            ## static+contiguous vs paged+continuous, writes bench/results/
	$(UV) run python bench/run_bench.py

serve:            ## run the HTTP server in the foreground
	PORT=$(PORT) $(UV) run python -m paged_engine.server

serve-demo:       ## start server, wait for /readyz, stream a completion, scrape /metrics, SIGTERM
	UV=$(UV) PORT=$(PORT) bash scripts/serve_demo.sh

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 $(IMAGE)

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
