FROM python:3.11-slim

WORKDIR /app

# Install minimal dependencies for real mode (requests)
RUN pip install --no-cache-dir requests==2.31.0 numpy

# Copy from repository-root build context (docker build -f sidecar/Dockerfile .)
COPY ./sidecar/metrics_collector.py /app/metrics_collector.py

# Make script executable
RUN chmod +x /app/metrics_collector.py

# Run as non-root user for security
RUN useradd -m -u 1000 metrics && chown -R metrics:metrics /app
USER metrics

# Default command
CMD ["python", "/app/metrics_collector.py"]
