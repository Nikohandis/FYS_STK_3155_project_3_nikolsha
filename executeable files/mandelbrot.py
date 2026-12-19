import time

import torch

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def mandelbrot(a, b, iterations):
    """Return a mask for points that remain in the Mandelbrot set."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(a[np.newaxis, :] + 1j * b[:, np.newaxis], dtype=np.complex64)
    z = np.zeros_like(c, dtype=np.complex64)

    in_set = np.ones(c.shape, dtype=bool)

    for _ in range(iterations):
        z[in_set] = z[in_set] * z[in_set] + c[in_set]
        newly_escaped = (np.abs(z) > 2) & in_set
        in_set[newly_escaped] = False

        if not in_set.any():
            break

    return in_set


# This function was partly generated with assistance from an LLM (GitHub Copilot) for GPU acceleration
def mandelbrot_torch(a, b, iterations, device):
    """Return complex values, an in-set mask, and escape times."""
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    shape = (b.numel(), a.numel())
    values = torch.empty(shape, dtype=torch.complex64, device=device)
    in_set = torch.empty(shape, dtype=torch.bool, device=device)
    escape_times = torch.empty(shape, dtype=torch.int32, device=device)

    rows_in_chunk = 512  # Process 512 rows at a time to manage memory usage

    for row_start in range(0, b.numel(), rows_in_chunk):
        b_chunk = b[row_start:row_start + rows_in_chunk]
        real, imaginary = torch.meshgrid(a, b_chunk, indexing="xy")
        c = torch.complex(real, imaginary)
        z = torch.zeros_like(c)
        escaped = torch.zeros_like(c, dtype=torch.bool)
        chunk_escape_times = torch.full(
            c.shape,
            iterations,
            dtype=torch.int32,
            device=device,
        )

        for n in range(iterations):
            z = torch.where(escaped, z, z.square() + c)
            newly_escaped = (~escaped) & (
                z.real.square() + z.imag.square() > 4
            )
            chunk_escape_times[newly_escaped] = n + 1
            escaped |= newly_escaped

            if escaped.all().item():
                break

        row_end = row_start + b_chunk.numel()
        values[row_start:row_end] = z
        in_set[row_start:row_end] = ~escaped
        escape_times[row_start:row_end] = chunk_escape_times

    return values, in_set, escape_times

class MandelbrotDataset:
    def __init__(self, function=mandelbrot_torch):
        self.function = function
        self._values = None
        self._in_set = None
        self._escape_times = None
        self._coordinates = None

    def calculate(
        self,
        iterations=100,
        coordinate_inputs=None,
        device=None,
    ):
        self.iterations = iterations
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self.device = device

        if coordinate_inputs is None:
            coordinate_inputs = (
                torch.linspace(-1, 1, 101, device=self.device),
                torch.linspace(-1, 1, 101, device=self.device),
            )
        self.coordinate_inputs = coordinate_inputs
        real_axis, imaginary_axis = coordinate_inputs

        values, in_set, escape_times = self.function(
            a=real_axis,
            b=imaginary_axis,
            iterations=iterations,
            device=self.device,
        )

        real_values, imaginary_values = torch.meshgrid(
            real_axis,
            imaginary_axis,
            indexing="xy",
        )
        self._coordinates = torch.stack(
            (real_values.reshape(-1), imaginary_values.reshape(-1)),
            dim=1,
        )
        self._values = values.reshape(-1)
        self._in_set = in_set.reshape(-1)
        self._escape_times = escape_times.reshape(-1)

    @property
    def values(self):
        return self._values

    @property
    def in_set(self):
        return self._in_set

    @property
    def escape_times(self):
        return self._escape_times

    @property
    def coordinates(self):
        return self._coordinates

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    aa = torch.linspace(-1.5, 0.5, 3001, device=device)
    bb = torch.linspace(-1.0, 1.0, 3001, device=device)
    iterations = 100
    print(f"Computing on {device}")

    start = time.time()

    values, in_set, escape_times = mandelbrot_torch(
        aa,
        bb,
        iterations,
        device,
    )
    plotted_escape_times = np.ma.masked_where(
        in_set.cpu().numpy(),
        escape_times.cpu().numpy(),
    )
    aa_plot = aa.cpu().numpy()
    bb_plot = bb.cpu().numpy()

    print(f"Computation time: {time.time() - start:.2f} seconds")

    color_map = plt.colormaps["plasma"].copy()
    color_map.set_bad("black")
    plt.figure(figsize=(10, 10))
    plt.imshow(
        plotted_escape_times,
        cmap=color_map,
        interpolation="nearest",
        origin="lower",
        extent=[aa_plot.min(), aa_plot.max(), bb_plot.min(), bb_plot.max()],
        norm=mcolors.LogNorm(vmin=1, vmax=iterations),
    )
    plt.colorbar(label="Escape time (iterations)")

    plt.xlabel("Real axis")
    plt.ylabel("Imaginary axis")
    plt.title("Mandelbrot escape time")

    plt.show()