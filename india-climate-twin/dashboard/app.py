"""
Streamlit dashboard for the India climate digital twin PoC.

Run with: streamlit run dashboard/app.py

Tabs:
  1. Overview      -- pipeline status, grid stats
  2. Forecast map   -- last observed / predicted / difference, rainfall or temp
  3. What-if         -- scenario sliders, rerun model, show delta map
  4. Validation      -- RMSE/MAE, skill vs climatology and persistence, time series
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go

from data.preprocess import prepare_all, denormalize_array, VARS
from models.unet import ClimateUNet
from models.scenario import load_model, run_scenario

st.set_page_config(page_title="India Climate Digital Twin -- PoC", layout="wide")

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "checkpoints", "best_model.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def get_data():
    return prepare_all()


@st.cache_resource
def get_model():
    if not os.path.exists(CHECKPOINT_PATH):
        return None, None
    return load_model(CHECKPOINT_PATH)


def predict_next_day(model, ckpt, X_window):
    with torch.no_grad():
        pred_norm = model(torch.tensor(X_window, device=DEVICE)).cpu().numpy()
    out = {}
    for i, v in enumerate(VARS):
        out[v] = denormalize_array(pred_norm[:, i], v, ckpt["stats"])[0]
    return out


def heatmap_figure(field, lat, lon, title, colorscale, zmid=None):
    fig = go.Figure(
        data=go.Heatmap(
            z=field,
            x=lon,
            y=lat,
            colorscale=colorscale,
            zmid=zmid,
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=480,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    fig.update_yaxes(autorange=True)
    return fig


st.title("AI-powered digital twin of India's climate")
st.caption(
    "Proof-of-concept: rainfall and temperature nowcasting from gridded data. "
    "Running on synthetic data shaped to IMD grid specs -- see README for swapping in real IMD/MOSDAC data."
)

data = get_data()
model, ckpt = get_model()

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Forecast map", "What-if scenario", "Validation"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grid resolution", "0.5 deg (demo)")
    c2.metric("Valid India cells", int(data["land_mask"].sum()))
    c3.metric("Days of data", data["raw_ds"].dims["time"])
    c4.metric("Model status", "trained" if model is not None else "not trained")

    if model is None:
        st.warning(
            "No trained model found. Run these from the project root first:\n\n"
            "```\npython data/generate_synthetic.py\npython models/train.py\n```"
        )
    else:
        n_params = sum(p.numel() for p in model.parameters())
        st.success(f"Model loaded: ClimateUNet, {n_params:,} parameters, running on {DEVICE}")

    st.subheader("Pipeline")
    st.markdown(
        """
1. **Data ingestion** -- IMD gridded rainfall/temperature (.GRD) and INSAT LST/SST/IMC (HDF5) parsed into a common `xarray.Dataset`
2. **Preprocessing** -- normalize, mask to valid India cells, stack last 7 days as input channels
3. **Model** -- compact U-Net predicts next-day rainfall, tmax, tmin per grid cell
4. **Validation** -- RMSE/MAE on held-out (latest, never-trained-on) days, skill score vs climatology and persistence baselines
5. **Dashboard** -- this app: forecast map, what-if scenario module, validation chartsn and cross simulation on synthetic data
        """
    )
    st.caption(
        "Note on scope: this PoC targets two variables (rainfall, temperature) over one "
        "demo grid as the problem statement specifies, not a fully data-assimilating physical "
        "climate simulation system."
    )

with tab2:
    if model is None:
        st.info("Train the model first (see Overview tab) to see forecast maps.")
    else:
        var_choice = st.radio("Variable", ["rainfall", "tmax", "tmin"], horizontal=True)
        day_choice = st.radio("View", ["Last observed", "Predicted (next day)", "Difference"], horizontal=True)

        X_test = data["splits"]["X_test"]
        y_test = data["splits"]["y_test"]
        lat, lon = data["lat"], data["lon"]
        v_idx = VARS.index(var_choice)

        last_window = X_test[-1:]
        pred = predict_next_day(model, ckpt, last_window)

        window = X_test.shape[1] // len(VARS)
        last_observed_norm = X_test[-1, v_idx * window + window - 1]
        last_observed = denormalize_array(last_observed_norm, var_choice, ckpt["stats"])

        predicted = pred[var_choice]

        unit = "mm/day" if var_choice == "rainfall" else "deg C"
        colorscale = "Blues" if var_choice == "rainfall" else "RdYlBu_r"

        if day_choice == "Last observed":
            fig = heatmap_figure(last_observed, lat, lon, f"Last observed {var_choice} ({unit})", colorscale)
        elif day_choice == "Predicted (next day)":
            fig = heatmap_figure(predicted, lat, lon, f"Predicted {var_choice}, next day ({unit})", colorscale)
        else:
            diff = predicted - last_observed
            fig = heatmap_figure(diff, lat, lon, f"Predicted minus observed {var_choice} ({unit})", "RdBu_r", zmid=0)

        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Mean over India: {np.nanmean(predicted if day_choice != 'Last observed' else last_observed):.2f} {unit}"
        )

with tab3:
    if model is None:
        st.info("Train the model first (see Overview tab) to use the scenario module.")
    else:
        st.markdown(
            "Perturb an input field and rerun the model. **This is a model-sensitivity test, "
            "not a physically coupled climate simulation** -- it shows what the trained model "
            "would predict under a shifted input, not a solved physical system."
        )
        temp_shift = st.slider("Temperature shift (deg C)", -3.0, 3.0, 0.0, 0.5)
        rain_scale = st.slider("Rainfall scale (%)", 50, 150, 100, 5) / 100.0

        X_test = data["splits"]["X_test"]
        last_window = X_test[-1:]
        result = run_scenario(model, ckpt, last_window, temp_shift_c=temp_shift, rain_scale=rain_scale)

        lat, lon = data["lat"], data["lon"]
        rain_delta = result["rainfall"]["delta"][0]

        fig = heatmap_figure(rain_delta, lat, lon, "Rainfall delta from scenario (mm/day)", "RdBu_r", zmid=0)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean rainfall delta", f"{np.nanmean(rain_delta):+.2f} mm/day")
        c2.metric("Max single-cell delta", f"{np.nanmax(np.abs(rain_delta)):+.2f} mm/day")
        increased_frac = float(np.nanmean(rain_delta > 0))
        c3.metric("Share of cells with increase", f"{increased_frac:.0%}")

with tab4:
    eval_path = os.path.join(os.path.dirname(__file__), "..", "models", "checkpoints", "eval_results.npy")
    if not os.path.exists(eval_path):
        st.info("Run `python models/evaluate.py` first to populate validation metrics.")
    else:
        results = np.load(eval_path, allow_pickle=True).item()
        cols = st.columns(len(results))
        for col, (v, r) in zip(cols, results.items()):
            col.metric(f"{v} RMSE", f"{r['rmse']:.2f}")
            col.metric(f"{v} skill vs persistence", f"{r['skill_vs_persistence']:+.1%}")

        st.subheader("Full metrics table")
        df = pd.DataFrame(results).T
        df.columns = ["RMSE", "MAE", "Climatology RMSE", "Persistence RMSE", "Skill vs climatology", "Skill vs persistence"]
        st.dataframe(df.style.format("{:.3f}"))

        st.caption(
            "Skill vs persistence is the more meaningful bar at a 1-day horizon: persistence "
            "(predicting tomorrow = today) is already a strong short-horizon baseline in "
            "meteorology, so beating it is the real test of model skill, not just beating "
            "the climatological average."
        )

st.divider()
st.caption(
    "ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 5. "
    "Synthetic-data PoC -- see README.md for swapping in real IMD/MOSDAC data."
)
