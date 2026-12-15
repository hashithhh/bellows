# Bellows server image (Definition of shipped, item 1). The model is not baked in: compose mounts
# a model directory at /model (a Hugging Face Qwen3 directory, or a Crucible directory written by
# scripts/convert_crucible.py). Needs the NVIDIA container runtime for --device cuda.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONPATH=/app/src

# Dependencies first, so a source change does not reinstall torch. The serving packages are in
# the test group (fastapi, uvicorn, safetensors, tokenizers via transformers); the lock pins them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra cu132 --group test

COPY src ./src
EXPOSE 8000
ENTRYPOINT ["uv", "run", "--no-sync", "python", "-m", "bellows.serve", "--host", "0.0.0.0", "--port", "8000", "--model-dir", "/model"]
