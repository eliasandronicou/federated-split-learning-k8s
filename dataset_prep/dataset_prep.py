"""
Dataset Preparation Job
========================

One-shot script run as a Kubernetes Job before any client starts.
It downloads full MNIST via urllib (no tensorflow/pytorch), slices it into
per-client splits and stores each slice as a tiny pickle in S3:

    datasets/splits_a{alpha}/client-{tier}-{idx}.pkl

Clients then download only their own slice instead of the full dataset.

IID distribution (30 clients, 60 k samples total)
--------------------------------------------------
  client-low-0  … client-low-9  : 10 clients × 1 000 samples = 10 000
  client-mid-0  … client-mid-9  : 10 clients × 2 000 samples = 20 000
  client-high-0 … client-high-9 : 10 clients × 3 000 samples = 30 000

Environment variables
---------------------
S3_ENDPOINT_URL       default: http://seaweedfs.mlflow.svc.cluster.local:8333
AWS_ACCESS_KEY_ID     default: test
AWS_SECRET_ACCESS_KEY default: test
FORCE_REGEN           default: false  set to "true" to purge and regenerate existing splits
"""

from __future__ import annotations

import gzip
import io
import os
import pickle
import struct
import sys
import urllib.request

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

S3_ENDPOINT   = os.getenv("S3_ENDPOINT_URL",       "http://seaweedfs.mlflow.svc.cluster.local:8333")
S3_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID",     "test")
S3_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "test")
S3_BUCKET     = "mlops-bucket"

S3_PREFIX = "datasets/splits"   # actual prefix used: datasets/splits_a{alpha}/

ALPHA        = float(os.getenv("ALPHA", "0.3"))    # Dirichlet concentration for non-IID
FORCE_REGEN  = os.getenv("FORCE_REGEN", "false").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# MNIST download helpers (pure stdlib)
# ---------------------------------------------------------------------------

_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
]

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}


def _fetch(filename: str, mirrors: list[str] | None = None) -> bytes:
    if mirrors is None:
        mirrors = _MIRRORS
    for mirror in mirrors:
        url = mirror + filename
        try:
            print(f"  GET {url}")
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as exc:
            print(f"    → failed ({exc})")
    raise RuntimeError(f"Could not download {filename}")


def _images(raw: bytes) -> np.ndarray:
    with gzip.open(io.BytesIO(raw)) as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        px = np.frombuffer(f.read(), dtype=np.uint8)
    return (px.reshape(n, rows * cols) / 255.0).astype(np.float32)  # (N, 784)


def _labels(raw: bytes) -> np.ndarray:
    with gzip.open(io.BytesIO(raw)) as f:
        _, n = struct.unpack(">II", f.read(8))
        lb = np.frombuffer(f.read(), dtype=np.uint8)
    return lb.astype(np.int32)


def download_mnist(cache_dir: str = "/tmp/mnist_prep") -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    os.makedirs(cache_dir, exist_ok=True)
    data: dict[str, bytes] = {}
    for key, fname in _FILES.items():
        path = os.path.join(cache_dir, fname)
        if os.path.exists(path):
            print(f"  Using cached {fname}")
            with open(path, "rb") as fh:
                data[key] = fh.read()
        else:
            raw = _fetch(fname)
            with open(path, "wb") as fh:
                fh.write(raw)
            data[key] = raw

    train_x = _images(data["train_images"])   # (60000, 784)
    train_y = _labels(data["train_labels"])   # (60000,)
    test_x  = _images(data["test_images"])    # (10000, 784)
    test_y  = _labels(data["test_labels"])    # (10000,)
    return train_x, train_y, test_x, test_y


def download_fashion_mnist(cache_dir: str = "/tmp/fashion_mnist_prep") -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    fashion_mirrors = ["http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"]
    os.makedirs(cache_dir, exist_ok=True)
    data: dict[str, bytes] = {}
    for key, fname in _FILES.items():
        path = os.path.join(cache_dir, fname)
        if os.path.exists(path):
            print(f"  Using cached {fname} from {cache_dir}")
            with open(path, "rb") as fh:
                data[key] = fh.read()
        else:
            raw = _fetch(fname, mirrors=fashion_mirrors)
            with open(path, "wb") as fh:
                fh.write(raw)
            data[key] = raw

    train_x = _images(data["train_images"])
    train_y = _labels(data["train_labels"])
    test_x = _images(data["test_images"])
    test_y = _labels(data["test_labels"])
    return train_x, train_y, test_x, test_y


def download_cifar10(cache_dir: str = "/tmp/cifar10_prep") -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    import tarfile
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "cifar-10-python.tar.gz")
    
    if not os.path.exists(path):
        print(f"  GET {url}")
        with urllib.request.urlopen(url, timeout=120) as r:
            with open(path, "wb") as f:
                f.write(r.read())
    else:
        print(f"  Using cached {path}")
        
    train_x_list, train_y_list = [], []
    with tarfile.open(path, "r:gz") as tar:
        for i in range(1, 6):
            member = tar.getmember(f"cifar-10-batches-py/data_batch_{i}")
            f = tar.extractfile(member)
            d = pickle.load(f, encoding="bytes")
            train_x_list.append(d[b"data"])
            train_y_list.append(d[b"labels"])
            
        member = tar.getmember("cifar-10-batches-py/test_batch")
        f = tar.extractfile(member)
        d = pickle.load(f, encoding="bytes")
        test_x = d[b"data"]
        test_y = np.array(d[b"labels"])
        
    train_x = np.concatenate(train_x_list)
    train_y = np.concatenate(train_y_list)
    
    train_x = train_x.astype(np.float32) / 255.0
    test_x = test_x.astype(np.float32) / 255.0
    
    return train_x, train_y.astype(np.int32), test_x, test_y.astype(np.int32)


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------

def _s3():
    import boto3
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        region_name="us-east-1",
    )


def _ensure_bucket(s3, bucket: str) -> None:
    from botocore.exceptions import ClientError
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as e:
        if int(e.response["Error"]["Code"]) == 404:
            s3.create_bucket(Bucket=bucket)
            print(f"Created bucket {bucket!r}")
        else:
            raise


def _key_exists(s3, bucket: str, key: str) -> bool:
    from botocore.exceptions import ClientError
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def _upload(s3, bucket: str, key: str, obj: dict) -> None:
    body = pickle.dumps(obj, protocol=4)
    s3.put_object(Bucket=bucket, Key=key, Body=body)
    kb = len(body) / 1024
    print(f"  Uploaded s3://{bucket}/{key}  ({kb:.0f} KB)")


# ---------------------------------------------------------------------------
# Tier config: (tier_name, num_clients, samples_per_client)
# 10×1000 + 10×2000 + 10×3000 = 60 000 = full MNIST training set
# ---------------------------------------------------------------------------

IID_TIERS = [
    ("low",  10, 1000),
    ("mid",  10, 2000),
    ("high", 10, 3000),
]

# ---------------------------------------------------------------------------
# Split generation
# ---------------------------------------------------------------------------

def _non_iid_splits(train_x, train_y, test_x, test_y, alpha):
    n_classes = 10
    rng = np.random.default_rng(42)

    client_names, client_targets = [], []
    for tier, n_tier_clients, spc in IID_TIERS:
        for idx in range(n_tier_clients):
            client_names.append(f"client-{tier}-{idx}")
            client_targets.append(spc)
    n_clients = len(client_names)

    def dirichlet_partition(x, y, targets):
        """Partition dataset x/y into n_clients splits using Dirichlet(alpha),
        guaranteeing each client gets exactly targets[i] samples."""
        # Group indices by class
        class_indices = [np.where(y == c)[0].copy() for c in range(n_classes)]
        for c in range(n_classes):
            rng.shuffle(class_indices[c])

        client_indices = [[] for _ in range(n_clients)]

        for c in range(n_classes):
            c_idx = class_indices[c]
            # Draw proportions for this class across clients
            props = rng.dirichlet(np.full(n_clients, alpha))
            # Weight by each client's target size so larger clients get more
            weighted = props * np.array(targets, dtype=float)
            weighted /= weighted.sum()
            # Allocate integer counts summing to len(c_idx)
            alloc = np.floor(weighted * len(c_idx)).astype(int)
            remainder = len(c_idx) - alloc.sum()
            fracs = weighted * len(c_idx) - alloc
            for top in np.argsort(-fracs)[:remainder]:
                alloc[top] += 1
            # Distribute
            cursor = 0
            for cli, cnt in enumerate(alloc):
                client_indices[cli].extend(c_idx[cursor:cursor + cnt].tolist())
                cursor += cnt

        # Now trim or pad each client to exactly its target
        result = []
        for cli in range(n_clients):
            idxs = np.array(client_indices[cli], dtype=np.intp)
            rng.shuffle(idxs)
            if len(idxs) < targets[cli]:
                # Shouldn't happen often, but sample with replacement to fill
                extra = rng.choice(len(x), targets[cli] - len(idxs), replace=True)
                idxs = np.concatenate([idxs, extra])
            else:
                idxs = idxs[:targets[cli]]
            result.append(idxs)
        return result

    train_indices = dirichlet_partition(train_x, train_y, client_targets)

    test_ratio = len(test_x) / len(train_x)
    test_targets = [max(1, round(t * test_ratio)) for t in client_targets]
    test_indices = dirichlet_partition(test_x, test_y, test_targets)

    splits = {}
    for cli, name in enumerate(client_names):
        tr_idx = train_indices[cli]
        te_idx = test_indices[cli]
        fx, fy = train_x[tr_idx], train_y[tr_idx]
        tx, ty = test_x[te_idx], test_y[te_idx]
        splits[name] = {"train_x": fx, "train_y": fy, "test_x": tx, "test_y": ty}

        tr_unique, tr_counts = np.unique(fy, return_counts=True)
        te_unique, te_counts = np.unique(ty, return_counts=True)
        print(f"  non_iid(α={alpha}) {name}: train={len(fx)} "
              f"train_classes={dict(zip(tr_unique.tolist(), tr_counts.tolist()))}  "
              f"test={len(tx)} "
              f"test_classes={dict(zip(te_unique.tolist(), te_counts.tolist()))}")

    return splits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _list_prefix(s3, bucket: str, prefix: str) -> list[str]:
    """Return all object keys under a given S3 prefix."""
    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def _purge_prefix(s3, bucket: str, prefix: str) -> None:
    """Delete all objects under a given S3 prefix."""
    keys = _list_prefix(s3, bucket, prefix)
    if not keys:
        return
    s3.delete_objects(
        Bucket=bucket,
        Delete={"Objects": [{"Key": k} for k in keys]},
    )
    print(f"  Purged {len(keys)} objects under s3://{bucket}/{prefix}")


def main() -> None:
    alpha  = ALPHA
    
    mnist_prefix = f"datasets/mnist_splits_a{alpha}"
    fashion_prefix = f"datasets/fashion_splits_a{alpha}"
    cifar10_prefix = f"datasets/cifar-10_splits_a{alpha}"

    print("=== Dataset Prep Job ===")
    print(f"  S3 endpoint : {S3_ENDPOINT}")
    print(f"  Alpha (α)   : {alpha}")

    # ── Connect to S3 ────────────────────────────────────────────────────────
    try:
        s3 = _s3()
        _ensure_bucket(s3, S3_BUCKET)
    except Exception as exc:
        print(f"[ERROR] Cannot connect to S3: {exc}")
        sys.exit(1)

    # ── Purge splits from any *different* alpha value ─────────────────────────
    all_keys = _list_prefix(s3, S3_BUCKET, "datasets/")
    stale_prefixes: set[str] = set()
    for key in all_keys:
        if "_splits_a" in key:
            slash_idx = key.index("/", key.index("_splits_a"))
            folder = key[: slash_idx + 1]    # e.g. 'datasets/mnist_splits_a0.1/'
            if folder not in (mnist_prefix + "/", fashion_prefix + "/", cifar10_prefix + "/"):
                stale_prefixes.add(folder)
                
    for stale in stale_prefixes:
        print(f"  Removing stale splits (different α): {stale}")
        _purge_prefix(s3, S3_BUCKET, stale)

    # ── Check if current splits already exist ────────────────────────────────
    sample_key_mnist = f"{mnist_prefix}/client-low-0.pkl"
    if _key_exists(s3, S3_BUCKET, sample_key_mnist):
        if not FORCE_REGEN:
            print(f"Splits already present in S3 ({sample_key_mnist}). Nothing to do.")
            sys.exit(0)
        print(f"FORCE_REGEN=true — purging existing splits")
        _purge_prefix(s3, S3_BUCKET, mnist_prefix + "/")
        _purge_prefix(s3, S3_BUCKET, fashion_prefix + "/")
        _purge_prefix(s3, S3_BUCKET, cifar10_prefix + "/")

    # ── MNIST ────────────────────────────────────────────────────────
    print("\nDownloading MNIST …")
    train_x, train_y, test_x, test_y = download_mnist()
    print(f"  train={len(train_x):,}  test={len(test_x):,}  shape={train_x.shape}")

    print(f"\nGenerating MNIST splits (α={alpha}) …")
    for name, split in _non_iid_splits(train_x, train_y, test_x, test_y, alpha).items():
        key = f"{mnist_prefix}/{name}.pkl"
        _upload(s3, S3_BUCKET, key, split)

    test_full_key_mnist = "datasets/testsets/mnist_test_full.pkl"
    if not _key_exists(s3, S3_BUCKET, test_full_key_mnist):
        _upload(s3, S3_BUCKET, test_full_key_mnist, {"test_x": test_x, "test_y": test_y})
        print(f"  Uploaded full MNIST test set → s3://{S3_BUCKET}/{test_full_key_mnist}")
    else:
        print(f"  Full MNIST test set already present: {test_full_key_mnist}")

    # ── Fashion-MNIST ────────────────────────────────────────────────────────
    print("\nDownloading Fashion-MNIST …")
    f_train_x, f_train_y, f_test_x, f_test_y = download_fashion_mnist()
    print(f"  train={len(f_train_x):,}  test={len(f_test_x):,}  shape={f_train_x.shape}")

    print(f"\nGenerating Fashion-MNIST splits (α={alpha}) …")
    for name, split in _non_iid_splits(f_train_x, f_train_y, f_test_x, f_test_y, alpha).items():
        key = f"{fashion_prefix}/{name}.pkl"
        _upload(s3, S3_BUCKET, key, split)

    test_full_key_fashion = "datasets/testsets/fashion_test_full.pkl"
    if not _key_exists(s3, S3_BUCKET, test_full_key_fashion):
        _upload(s3, S3_BUCKET, test_full_key_fashion, {"test_x": f_test_x, "test_y": f_test_y})
        print(f"  Uploaded full Fashion-MNIST test set → s3://{S3_BUCKET}/{test_full_key_fashion}")
    else:
        print(f"  Full Fashion-MNIST test set already present: {test_full_key_fashion}")

    # ── CIFAR-10 ────────────────────────────────────────────────────────
    print("\nDownloading CIFAR-10 …")
    c_train_x, c_train_y, c_test_x, c_test_y = download_cifar10()
    print(f"  train={len(c_train_x):,}  test={len(c_test_x):,}  shape={c_train_x.shape}")

    print(f"\nGenerating CIFAR-10 splits (α={alpha}) …")
    for name, split in _non_iid_splits(c_train_x, c_train_y, c_test_x, c_test_y, alpha).items():
        key = f"{cifar10_prefix}/{name}.pkl"
        _upload(s3, S3_BUCKET, key, split)

    test_full_key_cifar10 = "datasets/testsets/cifar-10_test_full.pkl"
    if not _key_exists(s3, S3_BUCKET, test_full_key_cifar10):
        _upload(s3, S3_BUCKET, test_full_key_cifar10, {"test_x": c_test_x, "test_y": c_test_y})
        print(f"  Uploaded full CIFAR-10 test set → s3://{S3_BUCKET}/{test_full_key_cifar10}")
    else:
        print(f"  Full CIFAR-10 test set already present: {test_full_key_cifar10}")

    print("\n=== Dataset prep complete ===")


if __name__ == "__main__":
    main()
