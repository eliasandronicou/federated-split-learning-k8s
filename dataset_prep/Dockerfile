# ============================================================
# Dataset Preparation Image
# ============================================================
# Downloads MNIST, slices into per-client Dirichlet splits,
# uploads to S3.  Used only by the dataset-prep Job.

FROM python:3.11-slim

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY dataset_prep/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY --chown=appuser:appuser dataset_prep/ ./dataset_prep/

USER appuser

CMD ["python", "dataset_prep/dataset_prep.py"]
