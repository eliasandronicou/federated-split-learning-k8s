# ============================================================
# Tinygrad Client Image  (~50 MiB RAM footprint)
# ============================================================
# Dependencies: tinygrad, numpy, requests  — no heavy frameworks.

FROM python:3.11-slim

# tinygrad's CPU backend compiles kernels via clang at runtime
RUN apt-get update && apt-get install -y --no-install-recommends clang && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY client/tinygrad/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Shared protocol
COPY --chown=appuser:appuser shared/ ./shared/

# Client code
COPY --chown=appuser:appuser client/tinygrad/ ./client/tinygrad/

USER appuser

EXPOSE 8001

ENV PYTHONUNBUFFERED=1

CMD ["python", "client/tinygrad/main.py"]
