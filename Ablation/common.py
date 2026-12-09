"""Shared data, metrics and result helpers for the benchmarks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


import os

BASELINES = Path(__file__).resolve().parent
PROJECT = BASELINES
DATASET_NAME = "Dataset_29l_ob"
WINDOW_DIR = Path(os.environ.get("OB_WINDOW_DIR", r"D:/WuChengbin/Research/DOxygen/Dataset/Dataset_29l_ob/WindowSamples_721"))
RESULTS_DIR = BASELINES / "Results" / "Bechmark_Dataset_29l_ob_WindowSamples_721"
TARGET = "o2_target"
SEED = 42
VARIABLES = [
    "thetao_mean", "so_mean", "uo_mean", "vo_mean", "zos_mean",
    "mlotst_mean", "siconc_mean", "sithick_mean", "fgco2", "talk",
    "tco2", "chl", "fe", "no3", "nppv", "ph", "phyc", "po4",
    "si", "spco2", "eastward_wind", "northward_wind", "wind_speed",
]
META_FEATURES = [
    "longitude", "latitude", "depth_indices",
    "region_id", "year", "month",
]
VALUE_FEATURES = [
    f"{variable}_{suffix}"
    for suffix in ("t", "t-1", "t-2", "t-3")
    for variable in VARIABLES
]
MASK_FEATURES = [f"{column}_mask" for column in VALUE_FEATURES]
O2_FEATURES = [item for lag in range(1, 4) for item in (f"o2_t-{lag}", f"o2_t-{lag}_mask")]
FEATURES = [*META_FEATURES, *VALUE_FEATURES, *MASK_FEATURES, *O2_FEATURES]
NEURAL_META_FEATURES = [
    feature for feature in META_FEATURES
    if feature not in {"region_id", "depth_indices"}
]
NEURAL_FEATURES = [
    *NEURAL_META_FEATURES, *VALUE_FEATURES, *MASK_FEATURES, *O2_FEATURES,
]


def files_for_split(split):
    directory = WINDOW_DIR / split
    parquet = sorted(directory.glob("o2_windows_*dbar.parquet"))
    csv_files = sorted(directory.glob("o2_windows_*dbar.csv"))
    compressed_csv = sorted(directory.glob("o2_windows_*dbar.csv.gz"))
    files = csv_files or parquet or compressed_csv
    if not files:
        raise FileNotFoundError(
            f"No prepared samples in {directory}. Run:\n"
            f"python -u {PROJECT / 'Dataset' / DATASET_NAME / 'prepare_window_samples.py'}"
        )
    return files


def load_split(split, limit=None, seed=SEED, columns=None):
    chunks = []
    columns = list(dict.fromkeys(columns or [*FEATURES, TARGET]))
    for path in files_for_split(split):
        frame = pd.read_parquet(path, columns=columns) if path.suffix == ".parquet" else pd.read_csv(
            path, usecols=columns, low_memory=False
        )
        chunks.append(frame)
    frame = pd.concat(chunks, ignore_index=True)
    if limit and len(frame) > limit:


        fraction = limit / len(frame)
        sampled = []
        for _, group in frame.groupby("region_id", sort=True):
            count = max(1, int(round(len(group) * fraction)))
            sampled.append(group.sample(n=min(count, len(group)), random_state=seed))
        frame = pd.concat(sampled, ignore_index=True).sample(frac=1, random_state=seed)
    mask_columns = [
        column for column in [
            *MASK_FEATURES, *[f"o2_t-{lag}_mask" for lag in range(1, 4)]
        ] if column in frame.columns
    ]
    if mask_columns:
        frame[mask_columns] = frame[mask_columns].fillna(0).astype(np.float32)
    return frame


def cgaf_sample_mask(frame):
    return (frame.year * 100 + frame.month >= 201404) & np.isfinite(frame[TARGET])


def load_all(train_limit=None, evaluation_limit=None, columns=None):
    return {
        "train": load_split("train", train_limit, columns=columns),
        "validation": load_split("validation", evaluation_limit, columns=columns),
        "test": load_split("test", evaluation_limit, columns=columns),
    }


def xy(frame, medians=None):
    x = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = x.median(numeric_only=True).fillna(0.0)
    x = x.fillna(medians).to_numpy(np.float32)
    y = frame[TARGET].to_numpy(np.float32)
    return x, y, medians


def metric(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def print_metric(split, value):
    print(
        f"{split:>10} | RMSE={value['rmse']:.4f} | "
        f"MAE={value['mae']:.4f} | R2={value['r2']:.4f}", flush=True,
    )


def save_result(model, metrics, metadata=None):
    directory = RESULTS_DIR / model
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "dataset": "Dataset_29l_ob WindowSamples_spatial_clean_721_trimmed t..t-3 depth-aware observation windows",
        "split": {
            "mode": "spatial point holdout",
            "train": "70% points",
            "validation": "20% points",
            "test": "10% points",
        },
        "features": len(FEATURES),
        "metrics": metrics,
        "metadata": metadata or {},
    }
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
