FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libespeak-ng1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY deploy/serve.py ./deploy/serve.py

# The base image is CPU-only. Use a target-specific NVIDIA/ROCm image and
# matching PyTorch wheel for accelerated deployments.
RUN uv sync --frozen --no-install-package torch \
    && uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0

ENV PYTHONUNBUFFERED=1 \
    FORM_MODEL_HOME=/opt/form-model \
    FORM_MODEL_DEVICE=cpu \
    FORM_MODEL_HOST=0.0.0.0

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "deploy/serve.py"]
