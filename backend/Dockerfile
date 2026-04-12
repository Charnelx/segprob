FROM nvidia/cuda:12.6.0-cudnn-runtime-ubuntu24.04

# Install Python 3.13 via deadsnakes PPA
RUN apt-get update && apt-get install -y \
    software-properties-common \
    curl \
    fonts-dejavu-core \
    ca-certificates \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y python3.13 python3.13-dev python3.13-venv \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.13 /usr/bin/python \
    && ln -sf /usr/bin/python3.13 /usr/bin/python3

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /code

# Copy dependency files first (layer caching)
COPY backend/pyproject.toml backend/uv.lock /code/

# Sync dependencies into .venv (cached layer)
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --frozen --no-install-project

# Sync project with dev dependencies (creates .venv with all deps including pytest)
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --frozen --dev

# Copy source code
COPY src/segprob /code/src/segprob
COPY backend/app /code/app
COPY backend/tests /code/tests

# Add .venv to PATH so 'uvicorn' and other tools are found
ENV PATH="/code/.venv/bin:$PATH"

ENV DATA_DIR=/data
ENV TORCH_CACHE_DIR=/root/.cache/torch
ENV PYTHONPATH=/code:/code/src

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
