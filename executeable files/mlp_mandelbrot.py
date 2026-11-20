import os
import sys
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# This function was partly generated with assistance from an LLM (GitHub Copilot)
# for GPU acceleration during rendering/calculation of z-values

def mandelbrot(a, b, N, device):
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)

    values = np.zeros((b.numel(), a.numel()), dtype=np.float32)

    rows_per_chunk = 256

    for row_start in range(0, b.numel(), rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, b.numel())
        b_chunk = b[row_start:row_end]

        c = torch.complex(
            a.unsqueeze(0).expand(b_chunk.numel(), -1),
            b_chunk.unsqueeze(1).expand(-1, a.numel()),
        )

        z = torch.zeros_like(c)

        escaped = torch.zeros(c.shape, dtype=torch.bool, device=device)
        distances = torch.zeros(c.shape, dtype=torch.float32, device=device)

        for _ in range(N):
            z = torch.where(escaped, z, z * z + c)

            magnitude = torch.abs(z)

            newly_escaped = (magnitude > 2) & ~escaped

            distances[newly_escaped] = magnitude[newly_escaped] - 2

            escaped |= newly_escaped

            if escaped.all().item():
                break

        values[row_start:row_end] = distances.cpu().numpy()

    return values


aa = np.linspace(-1.5, 0.5, 10001)
bb = np.linspace(-1.0, 1.0, 10001)
N = 50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Computing on {device}")

start = time.time()

value = mandelbrot(aa, bb, N, device)

print(f"Computation time: {time.time() - start:.2f} seconds")


# Viridis colormap with black for values <= 2
cmap = plt.colormaps["rainbow"].copy()
cmap.set_under("black")

plt.figure(figsize=(10, 10))

plt.imshow(
    value,
    cmap=cmap,
    norm=mcolors.Normalize(
        vmin=1e-6,
        vmax=value.max()
    ),
    interpolation="nearest",
    origin="lower",
    extent=[aa.min(), aa.max(), bb.min(), bb.max()],
)

plt.colorbar(label="Distance beyond |z| = 2")

plt.xlabel("Real axis")
plt.ylabel("Imaginary axis")
plt.title("Mandelbrot Set")

plt.show()