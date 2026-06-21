"""
Generates synthetic gridded rainfall/temperature data shaped to IMD's real
grid specifications, since live IMD/MOSDAC downloads need authenticated
access not available in this environment.

Real specs being matched:
  - IMD gridded rainfall: 0.25 deg x 0.25 deg, daily
    (https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html)
  - IMD gridded max/min temperature: 1.0 deg x 1.0 deg, daily
    (https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html)
  - India domain conventionally: lat 6.5N-38.5N, lon 66.5E-100.5E

To switch to real data: do not run this script. Instead populate
data/processed/gridded_climate.nc using data/parse_imd_grd.py and
data/parse_insat_hdf5.py, which write to the same schema this script
produces (see build_dataset() below for the exact schema).
"""

import numpy as np
import pandas as pd
import xarray as xr
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "processed")
os.makedirs(OUT_DIR, exist_ok=True)

LAT_MIN, LAT_MAX = 6.5, 38.5
LON_MIN, LON_MAX = 66.5, 100.5
RES = 0.5
N_DAYS = 240
START_DATE = "2024-01-01"
SEED = 42


def india_mask(lat_grid, lon_grid):
    """Rough India bounding mask, good enough to drop obviously-out-of-country
    cells for a synthetic demo. Replace with a real shapefile mask
    (e.g. via regionmask + a Survey of India boundary) for production use."""
    mask = np.ones_like(lat_grid, dtype=bool)
    mask &= (lat_grid >= 8) & (lat_grid <= 36)
    mask &= (lon_grid >= 68) & (lon_grid <= 97)
    mask &= ~((lat_grid > 30) & (lon_grid < 72))
    mask &= ~((lat_grid < 10) & (lon_grid > 93))
    mask &= ~((lat_grid > 33) & (lon_grid > 80))
    mask &= ~((lat_grid < 11) & (lon_grid < 74))
    return mask


def build_dataset(seed=SEED, n_days=N_DAYS, start_date=START_DATE, res=RES):
    rng = np.random.default_rng(seed)

    lats = np.arange(LAT_MIN, LAT_MAX, res)
    lons = np.arange(LON_MIN, LON_MAX, res)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    mask = india_mask(lat_grid, lon_grid)

    dates = pd.date_range(start_date, periods=n_days, freq="D")
    doy = dates.dayofyear.values

    rainfall = np.zeros((n_days, len(lats), len(lons)), dtype=np.float32)
    tmax = np.zeros((n_days, len(lats), len(lons)), dtype=np.float32)
    tmin = np.zeros((n_days, len(lats), len(lons)), dtype=np.float32)

    # coastal proxy: distance-based bump near the two coastlines (rough,
    # for synthetic realism only)
    west_coast_dist = np.abs(lon_grid - 73)
    east_coast_dist = np.abs(lon_grid - 88)
    coastal_factor = np.clip(1 - west_coast_dist / 10, 0, 1) + np.clip(
        1 - east_coast_dist / 10, 0, 1
    )

    for t, d in enumerate(doy):
        monsoon_strength = np.exp(-((d - 180) ** 2) / (2 * 55**2))
        rain_field = (
            2.0
            + monsoon_strength * 18 * (0.4 + 0.6 * coastal_factor)
            + np.where(lat_grid < 15, monsoon_strength * 6, 0)
        )
        rain_noise = rng.normal(0, 3.0, size=rain_field.shape)
        extreme = (rng.random(size=rain_field.shape) < 0.06) * rng.exponential(
            20, size=rain_field.shape
        )
        rain_field = np.clip(rain_field + rain_noise + extreme, 0, None)

        seasonal_temp = np.sin((d / 365.0) * 2 * np.pi - 1.4)
        temp_field = (
            32
            - (lat_grid - 8) * 0.55
            + seasonal_temp * 6
            - np.where((lon_grid > 78) & (lat_grid > 22), 2, 0)
        )
        temp_noise = rng.normal(0, 1.0, size=temp_field.shape)
        tmax_field = temp_field + temp_noise + rng.normal(3, 0.5, size=temp_field.shape)
        tmin_field = temp_field + temp_noise - rng.normal(5, 0.5, size=temp_field.shape)

        rainfall[t] = np.where(mask, rain_field, np.nan)
        tmax[t] = np.where(mask, tmax_field, np.nan)
        tmin[t] = np.where(mask, tmin_field, np.nan)

    ds = xr.Dataset(
        data_vars=dict(
            rainfall=(["time", "lat", "lon"], rainfall, {"units": "mm/day", "source": "synthetic"}),
            tmax=(["time", "lat", "lon"], tmax, {"units": "deg_C", "source": "synthetic"}),
            tmin=(["time", "lat", "lon"], tmin, {"units": "deg_C", "source": "synthetic"}),
        ),
        coords=dict(time=dates, lat=lats, lon=lons),
        attrs=dict(
            description="Synthetic gridded climate data shaped to IMD grid specs for PoC purposes",
            real_data_sources="https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html ; https://www.mosdac.gov.in/",
        ),
    )
    return ds


if __name__ == "__main__":
    ds = build_dataset()
    out_path = os.path.join(OUT_DIR, "gridded_climate.nc")
    ds.to_netcdf(out_path)
    n_valid = int(np.isfinite(ds["rainfall"].isel(time=0)).sum())
    print(f"Wrote {out_path}")
    print(f"Grid: {ds.sizes['lat']} x {ds.sizes['lon']}, {n_valid} valid India cells")
    print(f"Time range: {ds.time.values[0]} to {ds.time.values[-1]} ({ds.sizes['time']} days)")






