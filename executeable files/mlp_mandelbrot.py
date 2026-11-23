import os
import sys
from pathlib import Path
import time

import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

#original self-made function for mandelbrot set
def mandelbrot(a, b, N):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(a[np.newaxis, :] + 1j * b[:, np.newaxis], dtype=np.complex64)
    z = np.zeros_like(c, dtype=np.complex64)

    in_set = np.ones(c.shape, dtype=bool)

    for _ in range(N):
        z[in_set] = z[in_set] * z[in_set] + c[in_set]
        newly_escaped = (np.abs(z) > 2) & in_set
        in_set[newly_escaped] = False

        if not in_set.any():
            break

    return in_set


# This function was partly generated with assistance from an LLM (GitHub Copilot) for GPU acceleration

def mandelbrot_torch(a, b, N, device):
    """"""
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    values = torch.empty((b.numel(), a.numel()), dtype=torch.float32, device=device)

    rows_in_chunk = 512  # Process 512 rows at a time to manage memory usage

    for row_start in range(0, b.numel(), rows_in_chunk):
        b_chunk = b[row_start:row_start + rows_in_chunk]
        c = torch.complex(
            a.unsqueeze(0).expand(b_chunk.numel(), -1),
            b_chunk.unsqueeze(1).expand(-1, a.numel()),
        )
        z = torch.zeros_like(c)
        escaped = torch.zeros(c.shape, dtype=torch.bool, device=device)
        distances = torch.zeros(c.shape, dtype=torch.float32, device=device)

        for _ in range(N):
            z = torch.where(escaped, z, z * z + c)
            magnitude_squared = z.real * z.real + z.imag * z.imag
            newly_escaped = (~escaped) & (magnitude_squared > 4)
            distances[newly_escaped] = torch.sqrt(magnitude_squared[newly_escaped]) - 2
            escaped |= newly_escaped

            if escaped.all().item():
                break

        values[row_start:row_start + b_chunk.numel()] = distances

    return values.cpu().numpy()

if __name__ == "__main__":

    aa = np.linspace(-1.5, 0.5, 1001)
    bb = np.linspace(-1.0, 1.0, 1001)
    N = 500

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing on {device}")

    start = time.time()

    value = mandelbrot_torch(aa, bb, N, device)

    print(f"Computation time: {time.time() - start:.2f} seconds")


    # Viridis colormap with black for values <= 2
    cmap = plt.colormaps["twilight"].copy()
    cmap.set_under("black")

    plt.figure(figsize=(15, 15))

    plt.imshow(
        value,
        cmap=cmap,
        norm=mcolors.Normalize(
            vmin=1.0e-10,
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