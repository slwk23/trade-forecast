"""Small helpers shared by every stage."""

import hashlib
import random
import subprocess

import numpy as np
import yaml


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["data"]["series_file"]) as f:
        cfg["series"] = yaml.safe_load(f)["series"]
    with open(cfg["data"]["schema_file"]) as f:
        cfg["schema"] = yaml.safe_load(f)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_months(dates, n):
    """Shift a pandas Series of month-start dates by n months."""
    return (dates.dt.to_period("M") + n).dt.to_timestamp()
