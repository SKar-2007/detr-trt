# detr-trt — common developer tasks. Requires uv (https://astral.sh/uv).

.PHONY: install lint test check fixtures demo clean

install:
	uv venv --python 3.11
	uv pip install -e ".[dev,onnx,eval,server]"

lint:
	uv run ruff check src tests scripts

test:
	uv run pytest -v

check: lint test

# Regenerate the tiny sample images used by the demo and the tests.
fixtures:
	uv run python scripts/make_fixtures.py

# One-command FastAPI demo: http://127.0.0.1:8000/docs
demo:
	uv run detr-trt serve --onnx artifacts/inference_model.onnx --port 8000

# Containerized demo (CPU / ONNX Runtime by default).
docker-demo:
	docker build -f docker/Dockerfile -t detr-trt-demo .
	docker run --rm -p 8000:8000 detr-trt-demo

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
