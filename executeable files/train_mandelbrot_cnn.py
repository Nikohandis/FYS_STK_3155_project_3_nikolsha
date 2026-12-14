import time

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from mandelbrot import dataset, mandelbrot_torch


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
    """Train a network from feature rows to four Mandelbrot predictions.

    Each feature row contains the real and imaginary coordinates. The model
    outputs real(z), imaginary(z), normalized escape time, and a membership
    logit, in that order.
    """

    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)

    # Validate inputs.
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D matrix")
    if labels.ndim != 2:
        raise ValueError("labels must be a 1D or 2D array")
    if labels.shape[1] != 4:
        raise ValueError(
            "labels must contain real z, imaginary z, escape time, and in-set status"
        )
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

    features = features.to(device=device)
    labels = labels.to(device=device)

    model_layers = []
    input_size = features.shape[1]

    # Build hidden layers.
    for layer_size, activation_function in zip(hidden_sizes, activation_functions):
        model_layers.append(nn.Linear(input_size, layer_size))
        model_layers.append(activation_function())
        input_size = layer_size

    model_layers.append(nn.Linear(input_size, labels.shape[1]))
    model = nn.Sequential(*model_layers)
    model = model.to(device)

    loss_function_instance = loss_function()
    membership_loss = nn.BCEWithLogitsLoss()
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)

    progress_width = 30
    for epoch in range(epochs):
        for batch_start in range(0, features.shape[0], batch_size):
            batch_end = batch_start + batch_size
            batch_features = features[batch_start:batch_end]
            batch_labels = labels[batch_start:batch_end]
            predictions = model(batch_features)
            regression_loss = loss_function_instance(predictions[:, :3], batch_labels[:, :3])
            classification_loss = membership_loss(predictions[:, 3], batch_labels[:, 3])
            loss = regression_loss + classification_loss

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


def predict_in_batches(model, features, batch_size):
    """Predict from coordinate rows in batches.

    Return CPU rows of real(z), imaginary(z), normalized escape time, and
    membership logit.
    """
    predictions = []
    with torch.inference_mode():
        for batch_start in range(0, features.shape[0], batch_size):
            batch = features[batch_start:batch_start + batch_size]
            predictions.append(model(batch).cpu())
    return torch.cat(predictions)


def prepare_data(seed, iterations, grid_size, device):
    """Generate coordinates and return train/test splits for features and targets."""
    rng = np.random.default_rng(seed)
    coordinates_a = rng.uniform(-1.5, 0.5, size=grid_size).astype(np.float32)
    coordinates_b = rng.uniform(-1.0, 1.0, size=grid_size).astype(np.float32)
    data = dataset(function=mandelbrot_torch)
    data.calculate(
        iterations=iterations,
        coordinate_inputs=(coordinates_a, coordinates_b),
        device=device,
    )
    x = data.coordinates
    z_values = data.values
    escape_times = data.escape_times / iterations
    # Targets: real(z), imaginary(z), normalized escape time, and set membership.
    y = np.column_stack(
        (
            z_values.real,
            z_values.imag,
            escape_times,
            data.in_set.astype(np.float32),
        )
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        train_size=0.8,
        random_state=seed,
    )

    return x_train, x_test, y_train, y_test


def evaluate_model(model, x_test, y_test, iterations, batch_size, device):
    """Evaluate held-out [real, imaginary] coordinates and print metrics.

    Each model output row contains real(z), imaginary(z), normalized escape
    time, and membership logit, in that order.
    """
    test_features = torch.tensor(x_test, dtype=torch.float32, device=device)
    test_targets = torch.tensor(y_test, dtype=torch.float32)
    model.eval()
    test_predictions = predict_in_batches(model, test_features, batch_size)
    test_mse = nn.MSELoss()(test_predictions[:, :3], test_targets[:, :3]).item()
    print(f"Test regression MSE: {test_mse:.6f}")
    escape_time_mae = np.mean(
        np.abs(test_predictions[:, 2].numpy() - y_test[:, 2]) * iterations
    )
    print(f"Test escape-time MAE: {escape_time_mae:.2f} iterations")
    actual_test_in_set = test_targets[:, 3] >= 0.5
    predicted_test_in_set = test_predictions[:, 3] >= 0
    true_positives = (actual_test_in_set & predicted_test_in_set).sum().float()
    precision = (true_positives / predicted_test_in_set.sum().clamp_min(1)).item()
    recall = (true_positives / actual_test_in_set.sum().clamp_min(1)).item()
    print(f"In-set precision: {precision:.3f}; recall: {recall:.3f}")


def plot_escape_times(model, iterations, sample_count, batch_size, device):
    """Plot actual and predicted escape times over a coordinate grid.

    The model takes [real, imaginary] coordinate rows and outputs real(z),
    imaginary(z), normalized escape time, and membership logit.
    """
    plot_a = np.linspace(-1.5, 0.5, sample_count, dtype=np.float32)
    plot_b = np.linspace(-1.0, 1.0, sample_count, dtype=np.float32)
    start = time.perf_counter()
    _, plot_in_set, actual_escape_times = mandelbrot_torch(
        plot_a,
        plot_b,
        iterations,
        device,
    )
    calculation_time = time.perf_counter() - start
    print(f"Mandelbrot calculation time: {calculation_time:.2f} seconds")
    real_grid, imaginary_grid = np.meshgrid(plot_a, plot_b)
    plot_features = np.column_stack((real_grid.ravel(), imaginary_grid.ravel()))
    plot_features = torch.tensor(plot_features, dtype=torch.float32, device=device)
    predicted_outputs = predict_in_batches(model, plot_features, batch_size).numpy()
    predicted_escape_times = (
        np.clip(predicted_outputs[:, 2], 0, 1) * iterations
    ).reshape(actual_escape_times.shape)
    predicted_in_set = (predicted_outputs[:, 3] >= 0).reshape(actual_escape_times.shape)
    actual_escape_times = np.ma.masked_where(plot_in_set, actual_escape_times)
    predicted_escape_times = np.ma.masked_where(predicted_in_set, predicted_escape_times)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    color_map = plt.colormaps["rainbow"].copy()
    color_map.set_bad("black")
    escape_time_norm = mcolors.Normalize(vmin=1, vmax=iterations)
    plot_sections = (
        (
            actual_escape_times,
            "Mandelbrot escape times",
            "Escape time (iterations)",
        ),
        (
            predicted_escape_times,
            "Neural network escape-time predictions",
            "Predicted escape time (iterations)",
        ),
    )
    for axis, (values, title, colorbar_label) in zip(axes, plot_sections):
        plot = axis.pcolormesh(
            real_grid,
            imaginary_grid,
            values,
            shading="auto",
            cmap=color_map,
            norm=escape_time_norm,
        )
        axis.set_title(title)
        axis.set_xlabel("Real axis")
        axis.set_ylabel("Imaginary axis")
        axis.set_aspect("equal")
        figure.colorbar(plot, ax=axis, label=colorbar_label)

    figure.tight_layout()
    plt.show()


def main():
    """Prepare data, train the model, evaluate it, and plot escape times."""
    # Set reproducible training and plotting parameters.
    seed = 2026
    iterations = 200
    grid_size = 1024*2
    inference_batch_size = 8192
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate the training and test sets.
    x_train, x_test, y_train, y_test = prepare_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
    )

    # Train and evaluate the model.
    model = train_NN(
        x_train,
        y_train,
        hidden_sizes=(512, 256, 128, 64, 128, 256, 512),
        activation_functions=(nn.Sigmoid, nn.LeakyReLU, nn.LeakyReLU, nn.LeakyReLU, nn.SiLU, nn.SiLU, nn.SiLU),
        batch_size=12288,
        epochs=75,
        device=device,
        learning_rate=0.002,
    )
    evaluate_model(
        model,
        x_test,
        y_test,
        iterations=iterations,
        batch_size=inference_batch_size,
        device=device,
    )

    # Compare predicted and actual escape-time plots.
    plot_escape_times(
        model,
        iterations,
        sample_count=2048,
        batch_size=inference_batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
