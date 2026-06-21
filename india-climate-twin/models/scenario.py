"""
What-if scenario module.

IMPORTANT framing for your report: this perturbs an input field and reruns
the trained model's inference -- it shows what the MODEL would predict
under a shifted input, which reflects whatever spatial correlations the
model learned from training data. It is a model-sensitivity test, not a
physically coupled climate simulation (it does not solve any radiative
transfer, atmospheric dynamics, or energy balance equations). State this
distinction explicitly to judges -- overclaiming it as physical simulation
is a credibility risk, being upfront about the distinction is a strength.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from data.preprocess import VARS, denormalize_array
from models.unet import ClimateUNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model = ClimateUNet(in_channels=ckpt["in_channels"], out_channels=3).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def run_scenario(model, ckpt, X_window, temp_shift_c=0.0, rain_scale=1.0):
    """
    X_window: a single normalized input window, shape [1, input_window*n_vars, H, W],
              as produced by data/preprocess.py's build_windows().
    temp_shift_c: additive shift in degrees C applied to the tmax/tmin channels
                  BEFORE normalization is undone -- so we denormalize, shift
                  in physical units, then renormalize, to keep the shift
                  physically meaningful regardless of the z-score stats.
    rain_scale: multiplicative scale applied to the rainfall channels in
                physical units (e.g. 1.3 = +30% rainfall).
    """
    stats = ckpt["stats"]
    window = X_window.shape[1] // len(VARS)
    X_perturbed = X_window.copy()

    for i, v in enumerate(VARS):
        ch_start = i * window
        ch_end = ch_start + window
        phys = denormalize_array(X_perturbed[:, ch_start:ch_end], v, stats)
        if v == "rainfall":
            phys = phys * rain_scale
        elif v in ("tmax", "tmin"):
            phys = phys + temp_shift_c
        norm = (phys - stats[v]["mean"]) / (stats[v]["std"] + 1e-8)
        X_perturbed[:, ch_start:ch_end] = norm

    with torch.no_grad():
        baseline_pred = model(torch.tensor(X_window, device=DEVICE)).cpu().numpy()
        scenario_pred = model(torch.tensor(X_perturbed, device=DEVICE)).cpu().numpy()

    out = {}
    for i, v in enumerate(VARS):
        baseline_phys = denormalize_array(baseline_pred[:, i], v, stats)
        scenario_phys = denormalize_array(scenario_pred[:, i], v, stats)
        out[v] = dict(
            baseline=baseline_phys,
            scenario=scenario_phys,
            delta=scenario_phys - baseline_phys,
        )
    return out


if __name__ == "__main__":
    from data.preprocess import prepare_all

    data = prepare_all()
    checkpoint_path = os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.pt")
    if not os.path.exists(checkpoint_path):
        print("No trained checkpoint found. Run `python models/train.py` first.")
    else:
        model, ckpt = load_model(checkpoint_path)
        last_window = data["splits"]["X_test"][-1:]
        result = run_scenario(model, ckpt, last_window, temp_shift_c=2.0, rain_scale=0.7)
        for v, r in result.items():
            print(f"{v}: mean delta = {r['delta'].mean():.3f}")
