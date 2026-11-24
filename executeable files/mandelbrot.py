import os
import sys
from pathlib import Path
import time

import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")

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

    for n in range(N):
        z[in_set] = z[in_set] * z[in_set] + c[in_set]
        newly_escaped = (np.abs(z) > 2) & in_set
        in_set[newly_escaped] = False

        if not in_set.any():
            break

    return in_set


# This function was partly generated with assistance from an LLM (GitHub Copilot) for GPU acceleration
def mandelbrot_torch(a, b, N, device, boolean_only=True):
    """Return a boolean mask, or the final complex z values."""
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    if boolean_only:
        values = torch.empty((b.numel(), a.numel()), dtype=torch.bool, device=device)
    else:
        values = torch.empty((b.numel(), a.numel()), dtype=torch.complex64, device=device)

    rows_in_chunk = 512  # Process 512 rows at a time to manage memory usage

    for row_start in range(0, b.numel(), rows_in_chunk):
        b_chunk = b[row_start:row_start + rows_in_chunk]
        c = torch.complex(
            a.unsqueeze(0).expand(b_chunk.numel(), -1),
            b_chunk.unsqueeze(1).expand(-1, a.numel()),
        )
        z = torch.zeros_like(c)
        escaped = torch.zeros(c.shape, dtype=torch.bool, device=device)

        for n in range(N):
            z = torch.where(escaped, z, z * z + c)
            magnitude_squared = z.real * z.real + z.imag * z.imag
            newly_escaped = (~escaped) & (magnitude_squared > 4)
            escaped |= newly_escaped

            if escaped.all().item():
                break

        if boolean_only:
            values[row_start:row_start + b_chunk.numel()] = ~escaped
        else:
            values[row_start:row_start + b_chunk.numel()] = z

    return values.cpu().numpy()

class dataset:
    def __init__(self, function=mandelbrot_torch, boolean_only=True):
        self.function = function
        self.boolean_only = boolean_only
        self._values = None
        self._coordinates = None

    def calculate(self, 
                  iterations = 100, 
                  coordinate_inputs = (np.linspace(-1, 1, 101), np.linspace(-1, 1, 101)),
                  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        
        self.iterations = iterations
        self.coordinate_inputs = coordinate_inputs
        self.device = device
        function = self.function

        xx = coordinate_inputs[0]
        yy = coordinate_inputs[1]

        values = function(
            a=xx,
            b=yy,
            N=iterations,
            device=self.device,
            boolean_only=self.boolean_only,
        )

        real_values, imaginary_values = np.meshgrid(xx, yy)
        self._coordinates = np.column_stack(
            (real_values.ravel(), imaginary_values.ravel())
        )
        self._values = values.ravel()

    @property
    def values(self):
        return self._values

    @property
    def coordinates(self):
        return self._coordinates

if __name__ == "__main__":

    aa = np.linspace(-1.5, 0.5, 2001)
    bb = np.linspace(-1.0, 1.0, 2001)
    N = 100

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing on {device}")

    start = time.time()

    values = mandelbrot_torch(aa, bb, N, device)

    print(f"Computation time: {time.time() - start:.2f} seconds")


    plt.figure(figsize=(15, 10))
    plt.imshow(
        values,
        cmap="gray",
        interpolation="nearest",
        origin="lower",
        extent=[aa.min(), aa.max(), bb.min(), bb.max()],
    )
    plt.colorbar(label="In Mandelbrot set")

    plt.xlabel("Real axis")
    plt.ylabel("Imaginary axis")
    plt.title("Mandelbrot Set")

    plt.show()