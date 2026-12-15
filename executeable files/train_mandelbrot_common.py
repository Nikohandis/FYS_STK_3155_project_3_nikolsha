import time

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from mandelbrot import dataset, mandelbrot_torch


class MandelbrotMLP(nn.Sequential):
    """Fully connected model that predicts escape time and set membership."""

    def __init__(self, input_size, output_size, hidden_sizes, activation_functions):
        """Construct the hidden linear/activation layers and output layer."""
        layers = []
        for layer_size, activation_function in zip(
            hidden_sizes,
            activation_functions,
        ):
            layers.extend((nn.Linear(input_size, layer_size), activation_function()))
            input_size = layer_size
        layers.append(nn.Linear(input_size, output_size))
        super().__init__(*layers)


class ConvResidualBlock(nn.Module):
    """Convolutional residual block that preserves spatial resolution."""

    def __init__(self, channels):
        """Initialize two 3-by-3 convolutions and an SiLU activation."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.activation = nn.SiLU()

    def forward(self, features):
        """Add the block's convolutional features to the original features."""
        return self.activation(features + self.layers(features))


class MandelbrotCNN(nn.Module):
    """Convolutional patch encoder with an MLP prediction head."""

    def __init__(self):
        """Initialize three convolutional layers and an MLP prediction head."""
        super().__init__()
        self.convolutional_layers = nn.Sequential(
            # First layer learns simple, local patterns such as coordinate edges.
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            # Second layer combines nearby simple patterns into fractal features.
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            # 1x1 convolution mixes feature maps without expanding the receptive field.
            nn.Conv2d(32, 64, kernel_size=1),
            nn.SiLU(),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(64, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 2),
        )

    def forward(self, coordinate_image):
        """Encode coordinate patches and predict from the center pixel."""
        features = self.convolutional_layers(coordinate_image)
        center = features.shape[-1] // 2
        center_features = features[:, :, center, center]
        return self.output_mlp(center_features)


def format_classification_metrics(targets, predictions):
    """Format F1, precision, recall, and accuracy for set-membership predictions."""
    actual_in_set = targets[:, 1] >= 0.5
    predicted_in_set = predictions[:, 1] >= 0
    true_positives = (actual_in_set & predicted_in_set).sum().float()
    false_positives = (~actual_in_set & predicted_in_set).sum().float()
    false_negatives = (actual_in_set & ~predicted_in_set).sum().float()
    true_negatives = (~actual_in_set & ~predicted_in_set).sum().float()
    precision = (
        true_positives / (true_positives + false_positives).clamp_min(1)
    ).item()
    recall = (
        true_positives / (true_positives + false_negatives).clamp_min(1)
    ).item()
    f1 = (
        2 * true_positives
        / (2 * true_positives + false_positives + false_negatives).clamp_min(1)
    ).item()
    accuracy = (
        (true_positives + true_negatives)
        / (true_positives + true_negatives + false_positives + false_negatives)
    ).item()
    return (
        f"F1: {f1:.3f} | Precision: {precision:.3f}"
        f" | Recall: {recall:.3f} | Accuracy: {accuracy:.3f}"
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
    test_epoch=False,
    xtest=None,
    ytest=None,
):
    """Train a network to predict normalized escape time and membership."""
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D matrix")
    if labels.ndim != 2:
        raise ValueError("labels must be a 1D or 2D array")
    if labels.shape[1] != 2:
        raise ValueError("labels must contain escape time and in-set status")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same number of rows")
    if test_epoch and (xtest is not None or ytest is not None):
        if xtest is None or ytest is None:
            raise ValueError("xtest and ytest must be provided together")
        xtest = torch.as_tensor(xtest, dtype=torch.float32, device=device)
        ytest = torch.as_tensor(ytest, dtype=torch.float32)
        if xtest.ndim != 2 or xtest.shape[1] != features.shape[1]:
            raise ValueError("xtest must be a 2D matrix with the same feature columns")
        if ytest.ndim != 2 or ytest.shape[1] != 2:
            raise ValueError("ytest must contain two target columns")
        if xtest.shape[0] == 0 or xtest.shape[0] != ytest.shape[0]:
            raise ValueError("xtest and ytest must have the same non-zero row count")

    if len(hidden_sizes) != len(activation_functions):
        raise ValueError("provide one activation function for each hidden layer")
    if batch_size <= 0 or epochs <= 0 or learning_rate <= 0:
        raise ValueError("batch_size, epochs, and learning_rate must be positive")
    if any(size <= 0 for size in hidden_sizes):
        raise ValueError("hidden layer sizes must be positive")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    features = features.to(device=device)
    labels = labels.to(device=device)
    model = MandelbrotMLP(
        features.shape[1],
        labels.shape[1],
        hidden_sizes,
        activation_functions,
    ).to(device)

    # Escape time and set membership are learned together: changing the target
    # construction or removing one loss term changes both the model and metrics.
    loss_function_instance = loss_function()
    membership_loss = nn.BCEWithLogitsLoss()
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    progress_width = 30

    for epoch in range(epochs):
        # Mix spatially adjacent grid rows so each batch covers the plane broadly.
        sample_order = torch.randperm(features.shape[0], device=device)
        for batch_start in range(0, features.shape[0], batch_size):
            batch_indices = sample_order[batch_start:batch_start + batch_size]
            batch_features = features[batch_indices]
            batch_labels = labels[batch_indices]
            predictions = model(batch_features)
            regression_loss = loss_function_instance(
                predictions[:, 0],
                batch_labels[:, 0],
            )
            classification_loss = membership_loss(
                predictions[:, 1],
                batch_labels[:, 1],
            )
            loss = regression_loss + classification_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        completed_epochs = epoch + 1
        completed_bar = int(progress_width * completed_epochs / epochs)
        progress_bar = "#" * completed_bar + "-" * (progress_width - completed_bar)
        metrics_text = ""
        if test_epoch and xtest is not None and ytest is not None:
            model.eval()
            test_predictions = predict_in_batches(model, xtest, batch_size)
            metrics_text = " | " + format_classification_metrics(
                ytest,
                test_predictions,
            )
            model.train()

        print(
            f"\rEpochs: [{progress_bar}] {completed_epochs}/{epochs}{metrics_text}",
            end="",
            flush=True,
        )
    print()
    return model


def predict_in_batches(model, features, batch_size):
    """Predict Mandelbrot outputs in batches and return CPU rows."""
    predictions = []
    with torch.inference_mode():
        for batch_start in range(0, features.shape[0], batch_size):
            batch = features[batch_start:batch_start + batch_size]
            predictions.append(model(batch).cpu())
    return torch.cat(predictions)


def train_CNN(
    features,
    labels,
    loss_function=nn.MSELoss,
    optimizer_class=torch.optim.Adam,
    batch_size=256,
    epochs=20,
    learning_rate=0.005,
    device=None,
    grid_size=128,
    test_epoch=False,
    xtest=None,
    ytest=None,
):
    """Train the CNN to predict escape time and membership from coordinate patches."""
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)

    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != 2:
        raise ValueError("features must be a non-empty 2D matrix of coordinate pairs")
    if labels.ndim != 2:
        raise ValueError("labels must be a 1D or 2D array")
    if labels.shape[1] != 2:
        raise ValueError("labels must contain escape time and in-set status")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same number of rows")
    if test_epoch and (xtest is not None or ytest is not None):
        if xtest is None or ytest is None:
            raise ValueError("xtest and ytest must be provided together")
        xtest = torch.as_tensor(xtest, dtype=torch.float32, device=device)
        ytest = torch.as_tensor(ytest, dtype=torch.float32)
        if xtest.ndim != 2 or xtest.shape[1] != features.shape[1]:
            raise ValueError("xtest must be a 2D matrix with the same feature columns")
        if ytest.ndim != 2 or ytest.shape[1] != 2:
            raise ValueError("ytest must contain two target columns")
        if xtest.shape[0] == 0 or xtest.shape[0] != ytest.shape[0]:
            raise ValueError("xtest and ytest must have the same non-zero row count")

    if batch_size <= 0 or epochs <= 0 or learning_rate <= 0:
        raise ValueError("batch_size, epochs, and learning_rate must be positive")
    if grid_size < 2 or features.shape[0] != grid_size * grid_size:
        raise ValueError("features must contain grid_size squared grid points")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    features = features.to(device=device)
    labels = labels.to(device=device)

    model = MandelbrotCNN().to(device)
    loss_function_instance = loss_function()
    membership_loss = nn.BCEWithLogitsLoss()
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    progress_width = 30
    # Patch spacing scales with the training grid, so grid_size affects the
    # physical distance represented by one patch step.
    patch_spacing = 2.0 / (grid_size - 1)

    for epoch in range(epochs):
        # Shuffle points each epoch to avoid learning an unintended grid pattern.
        sample_order = torch.randperm(features.shape[0], device=device)
        for batch_start in range(0, features.shape[0], batch_size):
            batch_indices = sample_order[batch_start:batch_start + batch_size]
            batch_features = features[batch_indices]
            batch_labels = labels[batch_indices]
            coordinate_patches = make_coordinate_patches(
                batch_features,
                patch_spacing,
            )
            predictions = model(coordinate_patches)
            regression_loss = loss_function_instance(
                predictions[:, 0],
                batch_labels[:, 0],
            )
            classification_loss = membership_loss(
                predictions[:, 1],
                batch_labels[:, 1],
            )
            loss = regression_loss + classification_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        completed_epochs = epoch + 1
        completed_bar = int(progress_width * completed_epochs / epochs)
        progress_bar = "#" * completed_bar + "-" * (progress_width - completed_bar)
        metrics_text = ""
        if test_epoch and xtest is not None and ytest is not None:
            model.eval()
            test_predictions = predict_coordinates(
                model,
                xtest,
                batch_size=batch_size,
                grid_size=grid_size,
            )
            metrics_text = " | " + format_classification_metrics(
                ytest,
                test_predictions,
            )
            model.train()

        print(
            f"\rEpochs: [{progress_bar}] {completed_epochs}/{epochs}{metrics_text}",
            end="",
            flush=True,
        )
    print()
    return model


def make_coordinate_patches(features, patch_spacing):
    """Build 7-by-7 two-channel patches at a fixed coordinate spacing."""
    # The 49 neighboring points give the CNN local geometric context.
    # Try changing this offset range to test whether more or less context helps.
    offsets = torch.arange(-3, 4, dtype=features.dtype, device=features.device)
    offsets = offsets * patch_spacing
    real_offsets, imaginary_offsets = torch.meshgrid(
        offsets,
        offsets,
        indexing="xy",
    )
    real_coordinates = features[:, 0, None, None] + real_offsets
    imaginary_coordinates = features[:, 1, None, None] + imaginary_offsets
    return torch.stack((real_coordinates, imaginary_coordinates), dim=1)


def predict_coordinates(model, features, batch_size=4096, grid_size=128):
    """Predict outputs at arbitrary coordinates using fixed-scale patches."""
    features = torch.as_tensor(features, dtype=torch.float32)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != 2:
        raise ValueError("features must have real and imaginary coordinate columns")
    if batch_size <= 0 or grid_size < 2:
        raise ValueError("batch_size must be positive and grid_size must be at least 2")

    model_device = next(model.parameters()).device
    patch_spacing = 2.0 / (grid_size - 1)
    predictions = []
    with torch.inference_mode():
        for batch_start in range(0, features.shape[0], batch_size):
            batch = features[batch_start:batch_start + batch_size].to(model_device)
            coordinate_patches = make_coordinate_patches(batch, patch_spacing)
            predictions.append(model(coordinate_patches).cpu())
    return torch.cat(predictions)


def prepare_data(seed, iterations, grid_size, device, test_fraction=0.2):
    """Create randomized Cartesian data and a reproducible train/test split."""
    if test_fraction <= 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    # Random coordinates make the MLP sample the plane unevenly; seed controls
    # the split and is useful for repeatable experiments.
    coordinates_a = rng.uniform(-1.5, 0.5, size=grid_size).astype(np.float32)
    coordinates_b = rng.uniform(-1.0, 1.0, size=grid_size).astype(np.float32)
    data = dataset(function=mandelbrot_torch)
    data.calculate(
        iterations=iterations,
        coordinate_inputs=(coordinates_a, coordinates_b),
        device=device,
    )
    features = data.coordinates
    labels = make_targets(data.escape_times, data.in_set, iterations)
    return train_test_split(
        features,
        labels,
        train_size=1 - test_fraction,
        random_state=seed,
    )


def prepare_uniform_data(seed, iterations, grid_size, device):
    """Generate only the uniform Cartesian grid used for training."""
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    coordinates_a = np.linspace(-1.5, 0.5, grid_size, dtype=np.float32)
    coordinates_b = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    data = dataset(function=mandelbrot_torch)
    data.calculate(
        iterations=iterations,
        coordinate_inputs=(coordinates_a, coordinates_b),
        device=device,
    )
    x_train = data.coordinates
    y_train = make_targets(data.escape_times, data.in_set, iterations)
    return x_train, y_train


def prepare_uniform_test_data(
    seed,
    iterations,
    training_point_count,
    test_fraction,
):
    """Generate independent random test points for a uniform-grid training set."""
    if test_fraction <= 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    test_count = max(
        1,
        int(training_point_count * test_fraction / (1 - test_fraction)),
    )
    x_test = np.column_stack(
        (
            rng.uniform(-1.5, 0.5, size=test_count),
            rng.uniform(-1.0, 1.0, size=test_count),
        )
    ).astype(np.float32)
    y_test = calculate_point_targets(x_test, iterations)
    return x_test, y_test


def make_targets(escape_times, in_set, iterations):
    """Build normalized escape-time and membership targets."""
    return np.column_stack(
        (
            escape_times / iterations,
            in_set.astype(np.float32),
        )
    )


def calculate_point_targets(coordinates, iterations):
    """Calculate Mandelbrot targets for paired coordinate points."""
    real_coordinates = coordinates[:, 0]
    imaginary_coordinates = coordinates[:, 1]
    complex_coordinates = (
        real_coordinates + 1j * imaginary_coordinates
    ).astype(np.complex64)
    values = np.zeros(complex_coordinates.shape, dtype=np.complex64)
    escaped = np.zeros(complex_coordinates.shape, dtype=bool)
    escape_times = np.full(complex_coordinates.shape, iterations, dtype=np.int32)

    # Only active points are iterated; lowering iterations makes boundaries
    # coarser, while raising it improves detail at extra computational cost.
    for iteration in range(iterations):
        active = ~escaped
        values[active] = values[active] * values[active] + complex_coordinates[active]
        newly_escaped = active & (values.real ** 2 + values.imag ** 2 > 4)
        escape_times[newly_escaped] = iteration + 1
        escaped |= newly_escaped
        if escaped.all():
            break

    return make_targets(escape_times, ~escaped, iterations)


def evaluate_model(model, x_test, y_test, iterations, device, predictor):
    """Evaluate held-out coordinates and print regression/classification metrics."""
    test_features = torch.tensor(x_test, dtype=torch.float32, device=device)
    test_targets = torch.tensor(y_test, dtype=torch.float32)
    model.eval()
    test_predictions = predictor(model, test_features)
    # The first output is normalized by iterations, so multiply errors back
    # by iterations to report MAE in the intuitive unit of Mandelbrot iterations.
    test_mse = nn.MSELoss()(test_predictions[:, 0], test_targets[:, 0]).item()
    print(f"Test escape-time MSE: {test_mse:.6f}")
    escape_time_mae = np.mean(
        np.abs(test_predictions[:, 0].numpy() - y_test[:, 0]) * iterations
    )
    print(f"Test escape-time MAE: {escape_time_mae:.2f} iterations")
    actual_test_in_set = test_targets[:, 1] >= 0.5
    predicted_test_in_set = test_predictions[:, 1] >= 0
    true_positives = (actual_test_in_set & predicted_test_in_set).sum().float()
    precision = (true_positives / predicted_test_in_set.sum().clamp_min(1)).item()
    recall = (true_positives / actual_test_in_set.sum().clamp_min(1)).item()
    print(f"In-set precision: {precision:.3f}; recall: {recall:.3f}")


def plot_model_output(model, iterations, sample_count, device, predictor):
    """Plot actual and predicted escape times over full and zoomed ranges."""
    # Experiment with these coordinate ranges or sample_count to inspect
    # global structure, boundary detail, or the cost of a denser plot.
    coordinate_ranges = (
        (
            "Full coordinate range",
            np.linspace(-1.5, 0.5, sample_count, dtype=np.float32),
            np.linspace(-1.0, 1.0, sample_count, dtype=np.float32),
        ),
        (
            "Zoomed coordinate range",
            np.linspace(-0.60, -0.45, sample_count, dtype=np.float32),
            np.linspace(0.510, 0.660, sample_count, dtype=np.float32),
        ),
    )
    plot_results = []
    for range_name, real_coordinates, imaginary_coordinates in coordinate_ranges:
        start = time.perf_counter()
        _, in_set_mask, actual_escape_times = mandelbrot_torch(
            real_coordinates,
            imaginary_coordinates,
            iterations,
            device,
        )
        calculation_time = time.perf_counter() - start
        print(
            f"Mandelbrot calculation time ({range_name.lower()}): "
            f"{calculation_time:.2f} seconds"
        )

        real_grid, imaginary_grid = np.meshgrid(
            real_coordinates,
            imaginary_coordinates,
        )
        coordinate_features = torch.tensor(
            np.column_stack((real_grid.ravel(), imaginary_grid.ravel())),
            dtype=torch.float32,
            device=device,
        )
        predicted_outputs = predictor(model, coordinate_features).numpy()
        predicted_escape_times = (
            np.clip(predicted_outputs[:, 0], 0, 1) * iterations
        ).reshape(actual_escape_times.shape)
        predicted_escape_times = np.maximum(predicted_escape_times, 1)
        predicted_in_set_mask = (predicted_outputs[:, 1] >= 0).reshape(
            actual_escape_times.shape
        )
        # Masking in-set points separately makes the fractal boundary easier
        # to compare while retained escape times use the logarithmic color scale.
        plot_results.append(
            (
                range_name,
                real_coordinates,
                imaginary_coordinates,
                np.ma.masked_where(in_set_mask, actual_escape_times),
                np.ma.masked_where(predicted_in_set_mask, predicted_escape_times),
            )
        )

    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    color_map = plt.colormaps["turbo_r"].copy()
    color_map.set_bad("black")
    escape_time_norm = mcolors.LogNorm(vmin=1, vmax=iterations)
    for row, (
        range_name,
        real_coordinates,
        imaginary_coordinates,
        actual_escape_times,
        predicted_escape_times,
    ) in enumerate(plot_results):
        plot_sections = (
            (actual_escape_times, f"Actual escape times - {range_name}"),
            (predicted_escape_times, f"Predicted escape times - {range_name}"),
        )
        for axis, (escape_times, title) in zip(axes[row], plot_sections):
            plot = axis.pcolormesh(
                real_coordinates,
                imaginary_coordinates,
                escape_times,
                shading="auto",
                cmap=color_map,
                norm=escape_time_norm,
            )
            axis.set_title(title)
            axis.set_xlabel("Real axis")
            axis.set_ylabel("Imaginary axis")
            axis.set_aspect("equal")
            figure.colorbar(
                plot,
                ax=axis,
                label="Escape time (iterations, logarithmic scale)",
            )

    figure.tight_layout()
    plt.show()
