FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libespeak-ng1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY deploy/serve.py deploy/requirements.txt ./deploy/

# Install the tested dependency versions with a CPU-only Torch wheel. A separate
# requirements file prevents the generic lock from pulling in unused CUDA wheels.
RUN uv venv \
    && uv pip install \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match \
      --requirement deploy/requirements.txt \
    && uv pip install --no-deps .

ENV PYTHONUNBUFFERED=1 \
    FORM_MODEL_HOME=/opt/form-model \
    FORM_MODEL_DEVICE=cpu \
    FORM_MODEL_HOST=0.0.0.0

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "deploy/serve.py"]
