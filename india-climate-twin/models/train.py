"""
Trains ClimateUNet on the sliding-window dataset built by data/preprocess.py.

Loss is masked to valid India grid cells only -- without this, the model
wastes capacity learning to predict 0 over ocean/out-of-domain cells, which
were zero-filled in preprocessing for the convolution to operate on a dense
array.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
from data.preprocess import prepare_all
from models.unet import ClimateUNet

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

EPOCHS = 40
BATCH_SIZE = 8
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def masked_mse(pred, target, mask):
    """mask: [H, W] boolean tensor of valid India cells, broadcast over
    batch and channel dims."""
    diff2 = (pred - target) ** 2
    diff2 = diff2 * mask
    return diff2.sum() / (mask.sum() * pred.shape[0] * pred.shape[1] + 1e-8)


def make_batches(X, y, batch_size, shuffle=False):
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, n, batch_size):
        b = idx[start : start + batch_size]
        yield X[b], y[b]


def train():
    print(f"Device: {DEVICE}")
    data = prepare_all()
    splits = data["splits"]
    land_mask = torch.tensor(data["land_mask"], dtype=torch.float32, device=DEVICE)

    in_channels = splits["X_train"].shape[1]
    model = ClimateUNet(in_channels=in_channels, out_channels=3).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in make_batches(splits["X_train"], splits["y_train"], BATCH_SIZE, shuffle=True):
            xb = torch.tensor(xb, device=DEVICE)
            yb = torch.tensor(yb, device=DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = masked_mse(pred, yb, land_mask)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in make_batches(splits["X_val"], splits["y_val"], BATCH_SIZE):
                xb = torch.tensor(xb, device=DEVICE)
                yb = torch.tensor(yb, device=DEVICE)
                pred = model(xb)
                val_losses.append(masked_mse(pred, yb, land_mask).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                dict(
                    model_state=model.state_dict(),
                    in_channels=in_channels,
                    stats=data["stats"],
                    lat=data["lat"],
                    lon=data["lon"],
                ),
                os.path.join(CHECKPOINT_DIR, "best_model.pt"),
            )

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    print(f"Best val loss: {best_val:.4f}")
    print(f"Checkpoint saved to {os.path.join(CHECKPOINT_DIR, 'best_model.pt')}")

    np.save(os.path.join(CHECKPOINT_DIR, "history.npy"), history)
    return model, data


if __name__ == "__main__":
    train()
