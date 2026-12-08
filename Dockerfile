# syntax=docker/dockerfile:1
# Multi-stage build: CPU-only torch, non-root runtime, GPT-2 weights baked in by default.
#   docker build -t paged-attention-engine .                       # weights baked (fast cold start)
#   docker build --build-arg BAKE_WEIGHTS=0 -t paged-attention-engine:slim .   # fetch at start-up

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir uv==0.12.13
WORKDIR /app
# dependency layer first: only re-runs when the lockfile changes
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

FROM builder AS weights
ARG BAKE_WEIGHTS=1
ARG MODEL=openai-community/gpt2
ENV HF_HOME=/opt/hf
RUN mkdir -p /opt/hf && if [ "$BAKE_WEIGHTS" = "1" ]; then \
      /app/.venv/bin/python -c "from huggingface_hub import hf_hub_download as d; \
[d('${MODEL}', f) for f in ('config.json', 'model.safetensors', 'tokenizer.json')]"; \
    fi

FROM ${PYTHON_IMAGE} AS runtime
ARG BAKE_WEIGHTS=1
ARG MODEL=openai-community/gpt2
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home /app app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/src /app/src
COPY --from=weights --chown=app:app /opt/hf /opt/hf
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    MODEL=${MODEL} \
    PORT=8000 \
    NUM_KV_BLOCKS=512 \
    BLOCK_SIZE=16 \
    MAX_NUM_SEQS=32
# Baked image: never touch the network at start-up.
RUN if [ "$BAKE_WEIGHTS" = "1" ]; then echo "HF_HUB_OFFLINE=1" > /app/.hf_offline; fi
USER 10001:10001
EXPOSE 8000
STOPSIGNAL SIGTERM
ENTRYPOINT ["/bin/sh", "-c", "[ -f /app/.hf_offline ] && export HF_HUB_OFFLINE=1; exec python -m paged_engine.server"]
