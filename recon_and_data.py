"""
Reconstruction network + synthetic scene generator for the end-to-end demo.

The reconstructor is a small residual U-Net-ish CNN that maps a (depth-blurred,
noisy) sensor image back to the sharp scene.  It is the "algorithm" half of the
end-to-end pair; its weights are optimized jointly with the optics.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(4, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(4, cout),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ReconUNet(nn.Module):
    """Compact 2-level U-Net that predicts a residual to the input image."""

    def __init__(self, base=24):
        super().__init__()
        self.enc1 = ConvBlock(1, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.pool = nn.MaxPool2d(2)
        self.bott = ConvBlock(base * 2, base * 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)                 # H
        e2 = self.enc2(self.pool(e1))     # H/2
        b = self.bott(self.pool(e2))      # H/4
        d2 = self.dec2(torch.cat([self.up2(b), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return (x + self.head(d1)).clamp(0, 1)


# --------------------------------------------------------------------------- #
# Synthetic scenes: random "bars, discs and edges" — rich in spatial frequency #
# --------------------------------------------------------------------------- #
def make_scene_batch(batch, size=64, seed=None, device="cpu"):
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    imgs = torch.zeros(batch, 1, size, size, device=device)
    ys = torch.linspace(0, 1, size, device=device)
    yy, xx = torch.meshgrid(ys, ys, indexing="ij")
    for b in range(batch):
        img = torch.zeros(size, size, device=device)
        # random discs
        for _ in range(int(torch.randint(3, 8, (1,), generator=g))):
            cx, cy = torch.rand(2, generator=g, device=device)
            r = 0.05 + 0.18 * torch.rand(1, generator=g, device=device)
            val = 0.3 + 0.7 * torch.rand(1, generator=g, device=device)
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
            img = torch.where(mask, val * torch.ones_like(img), img)
        # random bars (high-frequency content)
        for _ in range(int(torch.randint(2, 6, (1,), generator=g))):
            x0 = torch.randint(0, size - 6, (1,), generator=g)
            w = int(torch.randint(1, 4, (1,), generator=g))
            val = 0.3 + 0.7 * torch.rand(1, generator=g, device=device)
            img[:, x0:x0 + w] = val
        imgs[b, 0] = img
    return imgs.clamp(0, 1)
