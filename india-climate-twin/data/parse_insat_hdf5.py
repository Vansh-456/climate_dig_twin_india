"""
Parser for INSAT-3D/3DR Level-2B products from MOSDAC (HDF5 format).

THIS IS THE FILE TO USE FOR REAL DATA. Point INSAT_DATA_DIR at files
downloaded manually from https://www.mosdac.gov.in/ (registration required).

Products referenced in the problem statement:
  3RIMG_L2B_LST  -- Land Surface Temperature
  3RIMG_L2B_SST  -- Sea Surface Temperature
  3RIMG_L2B_IMC  -- INSAT Multispectral Cloud / rainfall product

Notes on the format (documented here since this is most teams' first time
touching INSAT data):
  - Distributed as HDF5 (.h5) files, one file per observation time
    (INSAT-3D/3DR observes India multiple times per day, unlike IMD's
    once-daily gridded products -- you'll need to choose how to aggregate,
    e.g. daily mean/max, to align with IMD's daily cadence).
  - Each file's internal dataset/group names and scale_factor/add_offset
    attributes vary by product and by IMD/MOSDAC's periodic format
    revisions -- ALWAYS inspect a real downloaded file with
    `inspect_h5_structure()` below before assuming variable names.
  - Native resolution and geolocation differ from IMD's regular lat/lon
    grid -- regridding via something like xesmf/pyresample onto IMD's grid
    is typically needed before combining the two sources (see
    data/preprocess.py).
"""

import numpy as np
import xarray as xr
import h5py
import os
import glob

INSAT_DATA_DIR = os.environ.get("INSAT_DATA_DIR", "./raw_insat")


def inspect_h5_structure(filepath):
    """Print the internal structure of a real INSAT HDF5 file. Run this
    FIRST on one real downloaded file before writing any parsing code --
    dataset names and attribute conventions vary by product and revision,
    and should never be assumed without checking."""
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"  dataset: {name}  shape={obj.shape}  dtype={obj.dtype}")
            for k, v in obj.attrs.items():
                print(f"    attr {k}: {v}")
        else:
            print(f"  group: {name}")

    with h5py.File(filepath, "r") as f:
        print(f"Root attributes for {filepath}:")
        for k, v in f.attrs.items():
            print(f"  {k}: {v}")
        print("Structure:")
        f.visititems(visitor)


def read_insat_l2b(filepath, dataset_name, scale_attr="scale_factor", offset_attr="add_offset"):
    """
    Read a single INSAT L2B variable from an HDF5 file, applying
    scale/offset if present (common in INSAT products to store data as
    scaled integers).

    dataset_name must be confirmed via inspect_h5_structure() first --
    do not guess based on the product acronym alone.
    """
    with h5py.File(filepath, "r") as f:
        if dataset_name not in f:
            raise KeyError(
                f"'{dataset_name}' not found in {filepath}. "
                f"Run inspect_h5_structure('{filepath}') to see actual dataset names."
            )
        raw = f[dataset_name][:]
        attrs = dict(f[dataset_name].attrs)

    scale = float(attrs.get(scale_attr, 1.0))
    offset = float(attrs.get(offset_attr, 0.0))
    data = raw.astype(np.float32) * scale + offset

    fill_value = attrs.get("_FillValue", attrs.get("fill_value", None))
    if fill_value is not None:
        data[raw == fill_value] = np.nan

    return data


def regrid_to_target(source_data, source_lat, source_lon, target_lat, target_lon):
    """
    Nearest-neighbor regrid of INSAT data onto IMD's regular lat/lon grid.

    For a production submission, prefer area-weighted regridding via
    xesmf.Regridder or pyresample's kd_tree resampling instead of plain
    nearest-neighbor, since INSAT's native geolocation is not a simple
    regular grid. Nearest-neighbor is shown here as the fastest path to a
    working hackathon prototype.
    """
    from scipy.interpolate import griddata

    points = np.column_stack([source_lat.ravel(), source_lon.ravel()])
    values = source_data.ravel()
    valid = np.isfinite(values)

    target_lat_grid, target_lon_grid = np.meshgrid(target_lat, target_lon, indexing="ij")
    regridded = griddata(
        points[valid],
        values[valid],
        (target_lat_grid, target_lon_grid),
        method="nearest",
    )
    return regridded


if __name__ == "__main__":
    print(__doc__)
    print(f"INSAT_DATA_DIR is set to: {INSAT_DATA_DIR}")
    files = sorted(glob.glob(os.path.join(INSAT_DATA_DIR, "*.h5")))
    if files:
        print(f"Found {len(files)} file(s). Inspecting the first one:")
        inspect_h5_structure(files[0])
    else:
        print("No .h5 files found. Download from mosdac.gov.in and set INSAT_DATA_DIR, e.g.:")
        print("  INSAT_DATA_DIR=/path/to/insat/files python data/parse_insat_hdf5.py")
