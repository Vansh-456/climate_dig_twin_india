"""
Preprocessing pipeline: loads the common xarray.Dataset (produced by either
generate_synthetic.py or the real parsers) and builds sliding-window
input/output pairs for the model: last N days of fields -> next day's field.

Train/val/test splits are CHRONOLOGICAL, not random. Random shuffling of
time-series windows leaks information (adjacent days are strongly
autocorrelated) and inflates validation metrics in a way that will not
hold up under questioning -- this is one of the most common mistakes in
time-series ML and worth stating explicitly in your report as something
you deliberately avoided.
"""

import numpy as np
import xarray as xr
import os

PROCESSED_PATH = os.path.join(os.path.dirname(__file__), "processed", "gridded_climate.nc")
INPUT_WINDOW = 7
VARS = ["rainfall", "tmax", "tmin"]


def load_dataset(path=PROCESSED_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python data/generate_synthetic.py` first "
            f"(or point the real parsers at this same output path)."
        )
    return xr.open_dataset(path)


def normalize(ds, stats=None):
    """Per-variable z-score normalization. Returns normalized dataset and
    the stats dict (mean/std), so the same stats can be reapplied at
    inference and for de-normalizing predictions back to physical units."""
    if stats is None:
        stats = {}
        for v in VARS:
            stats[v] = dict(
                mean=float(ds[v].mean(skipna=True)),
                std=float(ds[v].std(skipna=True)),
            )
    ds_norm = ds.copy()
    for v in VARS:
        ds_norm[v] = (ds[v] - stats[v]["mean"]) / (stats[v]["std"] + 1e-8)
    return ds_norm, stats


def denormalize_array(arr, var_name, stats):
    return arr * stats[var_name]["std"] + stats[var_name]["mean"]


def fill_nan_for_model(ds):
    """Land/sea or out-of-domain NaN cells are set to 0 after normalization
    for the convolution to operate on a dense array; a land mask is kept
    separately so loss is only computed over valid India cells."""
    land_mask = np.isfinite(ds[VARS[0]].isel(time=0).values)
    ds_filled = ds.fillna(0.0)
    return ds_filled, land_mask


def build_windows(ds_filled, input_window=INPUT_WINDOW):
    """
    Build (X, y) arrays:
      X: [n_samples, input_window * n_vars, lat, lon]
      y: [n_samples, n_vars, lat, lon]  (the next day after each window)
    """
    arrs = {v: ds_filled[v].values for v in VARS}
    n_days, n_lat, n_lon = arrs[VARS[0]].shape
    n_samples = n_days - input_window

    X = np.zeros((n_samples, input_window * len(VARS), n_lat, n_lon), dtype=np.float32)
    y = np.zeros((n_samples, len(VARS), n_lat, n_lon), dtype=np.float32)

    for i in range(n_samples):
        channel = 0
        for v in VARS:
            X[i, channel : channel + input_window] = arrs[v][i : i + input_window]
            channel += input_window
        for j, v in enumerate(VARS):
            y[i, j] = arrs[v][i + input_window]

    return X, y


def chronological_split(X, y, train_frac=0.7, val_frac=0.15):
    """Earliest days -> train, middle -> val, latest -> test. Never shuffle."""
    n = X.shape[0]
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return dict(
        X_train=X[:n_train], y_train=y[:n_train],
        X_val=X[n_train : n_train + n_val], y_val=y[n_train : n_train + n_val],
        X_test=X[n_train + n_val :], y_test=y[n_train + n_val :],
    )


def prepare_all(path=PROCESSED_PATH, input_window=INPUT_WINDOW):
    ds = load_dataset(path)
    ds_norm, stats = normalize(ds)
    ds_filled, land_mask = fill_nan_for_model(ds_norm)
    X, y = build_windows(ds_filled, input_window)
    splits = chronological_split(X, y)
    return dict(splits=splits, stats=stats, land_mask=land_mask, lat=ds.lat.values, lon=ds.lon.values, raw_ds=ds)


if __name__ == "__main__":
    out = prepare_all()
    s = out["splits"]
    print(f"Train: {s['X_train'].shape} -> {s['y_train'].shape}")
    print(f"Val:   {s['X_val'].shape} -> {s['y_val'].shape}")
    print(f"Test:  {s['X_test'].shape} -> {s['y_test'].shape}")
    print(f"Valid India cells: {out['land_mask'].sum()} / {out['land_mask'].size}")
