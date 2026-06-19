# ============================================================
# Server Image — aggregation + ONNX conversion + MLflow
# ============================================================
# Dependencies: fastapi, uvicorn, numpy, onnx, onnxruntime, mlflow
# No torch / tensorflow needed on the server.

FROM python:3.11-slim

# Non-root user for security
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install deps first (cached when only code changes)
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy shared protocol module
COPY --chown=appuser:appuser shared/ ./shared/

# Copy server package
COPY --chown=appuser:appuser server/ ./server/

# Make server importable as a package
RUN touch server/__init__.py

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
