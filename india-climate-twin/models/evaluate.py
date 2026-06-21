"""
Evaluates the trained model on the held-out (chronologically latest) test
days, and reports the metrics ISRO judges will expect for "Prediction
Performance & Validation":

  - RMSE / MAE per variable, in physical units (de-normalized)
  - Skill score vs a climatological-mean baseline (predict "today equals
    the historical average for this time of year") -- a model that cannot
    beat this baseline has learned nothing useful
  - Skill score vs a persistence baseline (predict "tomorrow equals
    today") -- the standard null hypothesis in short-horizon forecasting
    literature; beating persistence is the real bar for a forecasting
    model to clear, since persistence is already a strong baseline at
    short horizons
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from data.preprocess import prepare_all, denormalize_array, VARS
from models.unet import ClimateUNet

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "best_model.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def rmse(pred, target, mask):
    diff2 = ((pred - target) ** 2) * mask
    return float(np.sqrt(diff2.sum() / (mask.sum() + 1e-8)))


def mae(pred, target, mask):
    diffa = np.abs(pred - target) * mask
    return float(diffa.sum() / (mask.sum() + 1e-8))


def evaluate():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"{CHECKPOINT_PATH} not found. Run `python models/train.py` first.")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model = ClimateUNet(in_channels=ckpt["in_channels"], out_channels=3).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    data = prepare_all()
    splits = data["splits"]
    land_mask = data["land_mask"]
    stats = data["stats"]

    X_test, y_test = splits["X_test"], splits["y_test"]

    with torch.no_grad():
        preds_norm = model(torch.tensor(X_test, device=DEVICE)).cpu().numpy()

    results = {}
    for i, v in enumerate(VARS):
        pred_phys = denormalize_array(preds_norm[:, i], v, stats)
        true_phys = denormalize_array(y_test[:, i], v, stats)

        # climatology baseline: mean of this variable over the TRAIN split only
        # (never peek at val/test when building a baseline -- same leakage
        # rule as the model itself)
        y_train = splits["y_train"]
        clim_value = denormalize_array(y_train[:, i], v, stats).mean(axis=0, keepdims=True)
        clim_pred = np.repeat(clim_value, true_phys.shape[0], axis=0)

        # persistence baseline: tomorrow = today. "Today" is the most recent
        # day in each input window, i.e. the last slice of the matching
        # variable's channel block in X_test.
        window = X_test.shape[1] // len(VARS)
        today_channel = i * window + (window - 1)
        persistence_norm = X_test[:, today_channel]
        persistence_phys = denormalize_array(persistence_norm, v, stats)

        mask3d = np.broadcast_to(land_mask, true_phys.shape)

        model_rmse = rmse(pred_phys, true_phys, mask3d)
        clim_rmse = rmse(clim_pred, true_phys, mask3d)
        persist_rmse = rmse(persistence_phys, true_phys, mask3d)

        model_mae = mae(pred_phys, true_phys, mask3d)

        skill_vs_clim = 1 - (model_rmse / (clim_rmse + 1e-8))
        skill_vs_persist = 1 - (model_rmse / (persist_rmse + 1e-8))

        results[v] = dict(
            rmse=model_rmse,
            mae=model_mae,
            climatology_rmse=clim_rmse,
            persistence_rmse=persist_rmse,
            skill_vs_climatology=skill_vs_clim,
            skill_vs_persistence=skill_vs_persist,
        )

    print(f"{'variable':<10} {'RMSE':>8} {'MAE':>8} {'clim_RMSE':>10} {'persist_RMSE':>13} {'skill_v_clim':>13} {'skill_v_persist':>16}")
    for v, r in results.items():
        print(
            f"{v:<10} {r['rmse']:>8.3f} {r['mae']:>8.3f} {r['climatology_rmse']:>10.3f} "
            f"{r['persistence_rmse']:>13.3f} {r['skill_vs_climatology']:>12.1%} {r['skill_vs_persistence']:>15.1%}"
        )

    print()
    print("Reading these numbers:")
    print("  skill_vs_climatology > 0 means the model beats predicting the historical average")
    print("  skill_vs_persistence > 0 means the model beats predicting 'tomorrow = today',")
    print("  which is the harder, more meaningful bar to clear at a 1-day horizon.")

    np.save(os.path.join(os.path.dirname(__file__), "checkpoints", "eval_results.npy"), results)
    return results


if __name__ == "__main__":
    evaluate()
