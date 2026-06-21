"""
Parser for IMD's gridded rainfall/temperature binary (.GRD) format.

THIS IS THE FILE TO USE FOR REAL DATA. Point IMD_DATA_DIR at files
downloaded manually from:
  Rainfall (0.25 x 0.25 deg): https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html
  Max temp (1.0 x 1.0 deg):   https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html
  Min temp (1.0 x 1.0 deg):   https://www.imdpune.gov.in/cmpg/Griddata/Min_1_Bin.html

IMD .GRD format notes (documented here since this trips up most teams
working with this data for the first time):
  - Flat binary files, one file per year, no header in most distributions
    (check the accompanying .txt/.pdf readme on the IMD page for the exact
    byte order and missing-value code for the specific product version you
    download -- these have changed across IMD's data revisions).
  - Data is typically stored as 4-byte big-endian or little-endian floats
    (verify against IMD's readme for your downloaded file -- do not assume).
  - Records are ordered day-by-day, each day is a flattened lat x lon grid
    in row-major order.
  - Rainfall grid: 1.0 deg or 0.25 deg resolution, India domain roughly
    6.5N-38.5N, 66.5E-100.5E depending on product.
  - Missing value is commonly -999 or -99.9 -- check the readme, this also
    varies by product/version.

This module gives you a working reader once you've confirmed those
parameters from the readme that ships with your specific download.
"""

import numpy as np
import xarray as xr
import pandas as pd
import os
import glob

IMD_DATA_DIR = os.environ.get("IMD_DATA_DIR", "./raw_imd")


def read_grd_file(filepath, n_lat, n_lon, n_days, dtype=">f4", missing_value=-999.0):
    """
    Read a single IMD .GRD binary file.

    Parameters
    ----------
    filepath : str
        Path to the .GRD file (one file is typically one year).
    n_lat, n_lon : int
        Grid dimensions for the product (e.g. 129 x 135 for 0.25deg rainfall,
        confirm against the specific product's readme).
    n_days : int
        Number of days in the file (365 or 366 for a full year).
    dtype : str
        Numpy dtype string. IMD files are big-endian by convention in most
        distributions ('>f4') but CONFIRM against your file's readme --
        little-endian ('<f4') distributions also exist.
    missing_value : float
        Sentinel value for missing data, replaced with np.nan.
    """
    raw = np.fromfile(filepath, dtype=dtype)
    expected = n_days * n_lat * n_lon
    if raw.size != expected:
        raise ValueError(
            f"{filepath}: expected {expected} values ({n_days} days x {n_lat} x {n_lon}), "
            f"got {raw.size}. Check n_lat/n_lon/n_days against this product's actual readme -- "
            f"grid dimensions vary by IMD product and have changed across data revisions."
        )
    arr = raw.reshape(n_days, n_lat, n_lon).astype(np.float32)
    arr[arr == missing_value] = np.nan
    return arr


def build_dataset_from_grd(
    data_dir=IMD_DATA_DIR,
    rainfall_pattern="rain_*.grd",
    n_lat=129,
    n_lon=135,
    lat_min=6.5,
    lon_min=66.5,
    res=0.25,
):
    """
    Build an xarray.Dataset matching the schema used by
    data/generate_synthetic.py, from real IMD .GRD files.

    n_lat/n_lon/lat_min/lon_min/res default to commonly cited 0.25deg
    rainfall grid values -- VERIFY these against the readme for your
    specific downloaded product before trusting output coordinates.
    """
    files = sorted(glob.glob(os.path.join(data_dir, rainfall_pattern)))
    if not files:
        raise FileNotFoundError(
            f"No files matching {rainfall_pattern} in {data_dir}. "
            f"Download from imdpune.gov.in and set IMD_DATA_DIR, "
            f"or run data/generate_synthetic.py for a synthetic demo instead."
        )

    all_rain = []
    all_dates = []
    for f in files:
        year = int("".join(filter(str.isdigit, os.path.basename(f)))[:4])
        n_days = 366 if pd.Timestamp(year=year, month=12, day=31).is_leap_year else 365
        arr = read_grd_file(f, n_lat, n_lon, n_days)
        all_rain.append(arr)
        all_dates.append(pd.date_range(f"{year}-01-01", periods=n_days, freq="D"))

    rainfall = np.concatenate(all_rain, axis=0)
    dates = all_dates[0].append(all_dates[1:]) if len(all_dates) > 1 else all_dates[0]

    lats = lat_min + np.arange(n_lat) * res
    lons = lon_min + np.arange(n_lon) * res

    ds = xr.Dataset(
        data_vars=dict(
            rainfall=(["time", "lat", "lon"], rainfall, {"units": "mm/day", "source": "IMD"}),
        ),
        coords=dict(time=dates, lat=lats, lon=lons),
    )
    return ds


if __name__ == "__main__":
    print(__doc__)
    print(f"IMD_DATA_DIR is set to: {IMD_DATA_DIR}")
    print("Set this env var to your downloaded .GRD files and re-run, e.g.:")
    print("  IMD_DATA_DIR=/path/to/imd/files python data/parse_imd_grd.py")
