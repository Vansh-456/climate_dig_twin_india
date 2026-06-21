# AI-Powered Digital Twin of India's Climate — Local Prototype

PoC for ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 5.
Predicts next-day gridded rainfall and temperature over India from the last
N days of gridded fields, with a what-if scenario module and a validation
dashboard.

## What's real vs synthetic in this prototype

This builds the **full, correct architecture** end to end, but trains and
demos on **synthetic data shaped to IMD's real grid specs** (0.25 deg
rainfall, 1.0 deg temperature, India bounding box), because the real IMD
Pune and MOSDAC archives require authenticated/manual download and aren't
reachable from an automated environment. Two files are built to be
swapped to flip this from synthetic to real:

| File | Synthetic now | Swap in for real |
|---|---|---|
| `data/generate_synthetic.py` | Generates fake gridded fields shaped to IMD specs | Stop calling this |
| `data/parse_imd_grd.py` | Documents the real `.GRD` binary format + working parser | Point `IMD_DATA_DIR` at real downloaded files from imdpune.gov.in |
| `data/parse_insat_hdf5.py` | Documents real INSAT L2B product structure + working parser | Point `INSAT_DATA_DIR` at real downloaded HDF5 files from mosdac.gov.in |

Everything downstream (the model, training loop, evaluation, dashboard)
is unchanged either way: they all consume a common `xarray.Dataset`
format (dims: `time, lat, lon`, variables: `rainfall, tmax, tmin`), so once
the parsers are pointed at real files, the rest of the pipeline runs as-is.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run order

```bash
# 1. Generate synthetic gridded data shaped to IMD specs -> data/processed/*.nc
python data/generate_synthetic.py

# 2. Train the model
python models/train.py

# 3. Evaluate against held-out days + climatology baseline
python models/evaluate.py

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

## Architecture

```
[IMD .GRD rainfall/temp] + [INSAT HDF5 LST/SST/IMC]
        v  (data/parse_imd_grd.py, data/parse_insat_hdf5.py)
[Common xarray.Dataset: time, lat, lon -> rainfall, tmax, tmin]
        v  (data/preprocess.py)
[Stack last N=7 days as input channels]
        v  (models/unet.py)
[ConvNet (U-Net style) -> next-day field prediction]
        v  (models/train.py, models/evaluate.py)
[RMSE / MAE vs held-out days, skill score vs climatology baseline]
        v
[dashboard/app.py: Streamlit map view, scenario slider, validation chart]
```

## Why this model architecture

Stacking the last 7 daily fields as input channels and predicting the next
day with a convolutional U-Net is a deliberate simplification vs. a full
ConvLSTM: it is far more realistic to get *working and validated* inside a
30-hour hackathon, while still being a legitimate, citable deep learning
approach for spatiotemporal gridded forecasting.

## Honest scope notes for your submission

- The "digital twin" framing in the problem statement implies a full
  data-assimilating physical simulation system. This prototype is
  correctly scoped as the PoC the problem statement actually asks for:
  two variables, one pilot region, short-term prediction, and a
  dashboard.
- The what-if scenario module is a **model-sensitivity perturbation**,
  not a physically coupled climate simulation. Say so explicitly in your
  report; judges with domain background will know the difference.
- Train/val/test splits are chronological (earliest days train, latest
  days held out), never randomly shuffled, since adjacent days are
  strongly autocorrelated and random splitting would leak information.
