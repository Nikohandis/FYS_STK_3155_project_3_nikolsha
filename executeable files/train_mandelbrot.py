import os
import sys
from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
print(torch.__version__, torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")

import numpy as np
from mandelbrot import dataset, mandelbrot_torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

seed = 2026
rng = np.random.default_rng(seed)
N = 100
grid_size = 3001
aa = rng.uniform(-1.5, 0.5, size=grid_size)
bb = rng.uniform(-1.0, 1.0, size=grid_size)

data = dataset(function=mandelbrot_torch, boolean_only=False)
data.calculate(iterations=N, coordinate_inputs=(aa, bb))
x = data.coordinates
z_values = data.values
y = np.column_stack((z_values.real, z_values.imag))

train_test_fraction = 8/10

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    train_size=train_test_fraction,
    random_state=seed,
)

def train_NN(
    features,
    labels,
    hidden_sizes=(32, 16),
    activation_functions=(nn.ReLU, nn.ReLU),
    loss_function=nn.MSELoss,
    optimizer_class=torch.optim.Adam,
    batch_size=256,
    epochs=20,
    learning_rate=0.005,
    device=None,
):
    """Train a model to predict the real and imaginary parts of z."""
    features = torch.as_tensor(features)
    labels = torch.as_tensor(labels)
    if len(labels.shape) == 1:
        labels = labels.reshape(-1, 1)

    if len(features.shape) != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D matrix")
    if len(labels.shape) != 2:
        raise ValueError("labels must be a 1D or 2D array")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same number of rows")
    if len(hidden_sizes) != len(activation_functions):
        raise ValueError("provide one activation function for each hidden layer")
    if batch_size <= 0 or epochs <= 0 or learning_rate <= 0:
        raise ValueError("batch_size, epochs, and learning_rate must be positive")
    for size in hidden_sizes:
        if size <= 0:
            raise ValueError("hidden layer sizes must be positive")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    training_data = TensorDataset(features, labels)
    training_batches = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=False,
    )

    model_layers = []
    input_size = features.shape[1]

    for layer_number in range(len(hidden_sizes)):
        layer_size = hidden_sizes[layer_number]
        activation_function = activation_functions[layer_number]
        model_layers.append(nn.Linear(input_size, layer_size))
        model_layers.append(activation_function())
        input_size = layer_size

    model_layers.append(nn.Linear(input_size, labels.shape[1]))
    model = nn.Sequential(*model_layers)
    model = model.to(device)

    loss_function_instance = loss_function()
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)

    progress_width = 15
    for epoch in range(epochs):
        for batch_features, batch_labels in training_batches:
            batch_features = batch_features.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device=device, dtype=torch.float32)

            predictions = model(batch_features)
            loss = loss_function_instance(predictions, batch_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        completed_epochs = epoch + 1
        completed_bar = int(progress_width * completed_epochs / epochs)
        progress_bar = "#" * completed_bar + "-" * (progress_width - completed_bar)
        print(
            f"\rEpochs: [{progress_bar}] {completed_epochs}/{epochs}",
            end="",
            flush=True,
        )
    print()

    return model

if __name__ == "__main__":
    model = train_NN(
        x_train,
        y_train,
        hidden_sizes=(1024,),
        activation_functions=(nn.LeakyReLU,),
        batch_size=2024,
        epochs=5,
    )

    device = next(model.parameters()).device
    test_features = torch.tensor(x_test, dtype=torch.float32, device=device)
    test_targets = torch.tensor(y_test, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        test_predictions = model(test_features)

    test_mse = nn.MSELoss()(test_predictions, test_targets).item()
    print(f"Test MSE: {test_mse:.6f}")

    plot_sample_count = 2001
    aa_plot = np.linspace(-1.5, 0.5, plot_sample_count)
    bb_plot = np.linspace(-1.0, 1.0, plot_sample_count)
    N = 100

    start = time.time()
    final_z = mandelbrot_torch(
        aa_plot,
        bb_plot,
        N,
        device,
        boolean_only=False,
    )
    actual_values = np.maximum(np.abs(final_z) - 2, 0)

    print(f"Mandelbrot calculation time: {time.time() - start:.2f} seconds")

    real_grid, imaginary_grid = np.meshgrid(aa_plot, bb_plot)
    plot_features = np.column_stack(
        (real_grid.ravel(), imaginary_grid.ravel())
    )
    plot_features = torch.tensor(
        plot_features,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        predicted_z_parts = model(plot_features).cpu().numpy()
    predicted_z = predicted_z_parts[:, 0] + 1j * predicted_z_parts[:, 1]
    predicted_z = predicted_z.reshape(actual_values.shape)
    model_values = np.maximum(np.abs(predicted_z) - 2, 0)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    color_map = plt.colormaps["twilight"].copy()
    color_map.set_under("black")

    actual_plot = axes[0].pcolormesh(
        real_grid,
        imaginary_grid,
        actual_values,
        shading="auto",
        cmap=color_map,
        norm=mcolors.Normalize(
            vmin=1e-6,
            vmax=max(float(actual_values.max()), 1e-5),
        ),
    )
    axes[0].set_title("Mandelbrot set")
    model_plot = axes[1].pcolormesh(
        real_grid,
        imaginary_grid,
        model_values,
        shading="auto",
        cmap=color_map,
        norm=mcolors.Normalize(
            vmin=1e-6,
            vmax=max(float(model_values.max()), 1e-5),
        ),
    )
    axes[1].set_title("Neural network predictions")
    figure.colorbar(actual_plot, ax=axes[0], label="Distance beyond |z| = 2")
    figure.colorbar(model_plot, ax=axes[1], label="Predicted distance beyond |z| = 2")

    for axis in axes:
        axis.set_xlabel("Real axis")
        axis.set_ylabel("Imaginary axis")
        axis.set_aspect("equal")

    figure.tight_layout()
    plt.show()
