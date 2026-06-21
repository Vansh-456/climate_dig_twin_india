"""
A compact U-Net for next-day gridded field prediction.

Input:  [batch, input_window * n_vars, H, W]  (last N days stacked as channels)
Output: [batch, n_vars, H, W]                  (next day's predicted field)

This is the deliberate hackathon-scope choice over a full ConvLSTM: treating
the time dimension as input channels to a 2D CNN is far more realistic to
train and validate in limited time, while still being a legitimate,
citable approach for short-horizon spatiotemporal forecasting. The
architecture is small on purpose -- India's grid at usable hackathon
resolution is a modest-sized image, and a deep ImageNet-scale network
would overfit a few hundred days of training data badly.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ClimateUNet(nn.Module):
    def __init__(self, in_channels, out_channels=3, base_filters=32):
        super().__init__()
        f = base_filters

        self.enc1 = ConvBlock(in_channels, f)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(f, f * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(f * 2, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = ConvBlock(f * 4, f * 2)
        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = ConvBlock(f * 2, f)

        self.out_conv = nn.Conv2d(f, out_channels, 1)

    def forward(self, x):
        # pad H,W to be divisible by 4 for the two pooling steps, then crop back
        _, _, h, w = x.shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        x = nn.functional.pad(x, (0, pad_w, 0, pad_h))

        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        u2 = self.up2(b)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        out = self.out_conv(d1)
        return out[:, :, :h, :w]


if __name__ == "__main__":
    model = ClimateUNet(in_channels=21, out_channels=3)
    dummy = torch.randn(2, 21, 64, 62)
    out = model(dummy)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {n_params:,}")
