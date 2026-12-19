import time

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from mandelbrot import MandelbrotDataset, mandelbrot_torch


class MandelbrotMLP(nn.Sequential):
    """Fully connected model that predicts escape time and set membership."""

    def __init__(self, input_size, output_size, hidden_sizes, activation_functions):
        """Construct the hidden linear/activation layers and output layer."""
        # Build the network one hidden layer at a time. The input size of each
        # linear layer is the output size of the previous layer.
        layers = []
        for layer_size, activation_function in zip(
            hidden_sizes,
            activation_functions,
        ):
            # A linear layer learns a weighted combination of all inputs,
            # then the activation introduces a nonlinear transformation.
            layers.extend((nn.Linear(input_size, layer_size), activation_function()))
            input_size = layer_size
        # The final layer has one output for normalized escape time and one
        # output for set-membership logits.
        layers.append(nn.Linear(input_size, output_size))
        super().__init__(*layers)


def format_classification_metrics(targets, predictions):
    """Format F1, precision, recall, and accuracy for set-membership predictions."""
    # Ensure the target tensor is on the same device and has a float type
    # that is safe to use when the metrics are converted to Python values.
    targets = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=predictions.device,
    )
    # Target column 1 contains 0/1 labels, while prediction column 1 contains
    # logits. A logit >= 0 means the model's probability is >= 0.5.
    actual_in_set = targets[:, 1] >= 0.5
    predicted_in_set = predictions[:, 1] >= 0
    # & compares tensors element by element, so these are all boolean masks.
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


def train_nn(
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
    xtest=None,
    ytest=None,
    regularization_type=None,
    regularization_lambda=0.0,
):
    """Train a network to predict normalized escape time and membership."""
    # as_tensor avoids copying when the input is already a tensor. Moving
    # float data to an explicit dtype keeps both loss functions consistent.
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    # Also allow a 1-column label tensor from callers that do not reshape it.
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
    if xtest is not None or ytest is not None:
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
    if regularization_type not in (None, "l1", "l2"):
        raise ValueError("regularization_type must be None, 'l1', or 'l2'")
    if regularization_lambda < 0:
        raise ValueError("regularization_lambda must be non-negative")
    if regularization_type is None and regularization_lambda != 0:
        raise ValueError("regularization_type is required for a non-zero lambda")
    if any(size <= 0 for size in hidden_sizes):
        raise ValueError("hidden layer sizes must be positive")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # .to(device) moves tensors and model parameters to CPU or GPU together.
    # All tensors used in one forward pass must be on the same device.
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
    # BCEWithLogitsLoss accepts raw output logits, so no sigmoid is needed
    # at the end of the network.
    membership_loss = nn.BCEWithLogitsLoss()
    # Penalize weight matrices while leaving the linear-layer biases unregularized.
    regularized_parameters = tuple(
        parameter
        for parameter in model.parameters()
        if parameter.ndim > 1
    )
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    progress_width = 30

    for epoch in range(epochs):
        # randperm gives every training row a unique shuffled position. This
        # prevents batches from always following the original grid order.
        sample_order = torch.randperm(features.shape[0], device=device)
        for batch_start in range(0, features.shape[0], batch_size):
            # batch_start is the beginning of a contiguous slice in the shuffled
            # row order. The final batch may contain fewer than batch_size rows.
            batch_indices = sample_order[batch_start:batch_start + batch_size]
            batch_features = features[batch_indices]
            batch_labels = labels[batch_indices]
            predictions = model(batch_features)
            # predictions[:, 0] selects escape time, while predictions[:, 1]
            # selects membership logits. Tensor indexing is [row, column].
            regression_loss = loss_function_instance(
                predictions[:, 0],
                batch_labels[:, 0],
            )
            classification_loss = membership_loss(
                predictions[:, 1],
                batch_labels[:, 1],
            )
            loss = regression_loss + classification_loss
            if regularization_lambda:
                if regularization_type == "l1":
                    # abs().sum() penalizes the total absolute weight magnitude.
                    regularization_loss = sum(
                        parameter.abs().sum()
                        for parameter in regularized_parameters
                    )
                else:
                    # square().sum() penalizes large weight values more strongly.
                    regularization_loss = sum(
                        parameter.square().sum()
                        for parameter in regularized_parameters
                    )
                loss = loss + regularization_lambda * regularization_loss

            optimizer.zero_grad()
            # backward() computes gradients using the PyTorch autograd graph.
            loss.backward()
            optimizer.step()

        completed_epochs = epoch + 1
        completed_bar = int(progress_width * completed_epochs / epochs)
        progress_bar = "#" * completed_bar + "-" * (progress_width - completed_bar)
        metrics_text = ""
        if xtest is not None and ytest is not None:
            # eval disables training-only behavior; train restores normal mode.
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
    # inference_mode disables gradient tracking, which reduces memory use
    # and speeds up prediction because no training graph is needed.
    model_device = next(model.parameters()).device
    with torch.inference_mode():
        for batch_start in range(0, features.shape[0], batch_size):
            # Features and model parameters must be on the same device. Moving
            # only the current batch keeps the rest of the test data from
            # unnecessarily occupying GPU memory.
            batch = features[
                batch_start:batch_start + batch_size
            ].to(model_device)
            # Move predictions to CPU before concatenating. This also makes
            # NumPy conversion and matplotlib plotting portable across devices.
            predictions.append(model(batch).cpu())
    # cat joins the batch tensors along the row dimension. It does not
    # add a new dimension because dim is the default 0.
    return torch.cat(predictions)


def prepare_data(seed, iterations, grid_size, device, test_fraction=0.2):
    """Create randomized Cartesian data and a reproducible train/test split."""
    if test_fraction <= 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be between 0 and 1")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Random coordinates make the MLP sample the plane unevenly; seed controls
    # the split and is useful for repeatable experiments.
    coordinates_a = -1.5 + 2.0 * torch.rand(grid_size, generator=generator)
    coordinates_b = -1.0 + 2.0 * torch.rand(grid_size, generator=generator)
    data = MandelbrotDataset(function=mandelbrot_torch)
    # The dataset stores coordinates as a two-column tensor:
    # real coordinate in column 0 and imaginary coordinate in column 1.
    data.calculate(
        iterations=iterations,
        coordinate_inputs=(coordinates_a, coordinates_b),
        device=device,
    )
    features = data.coordinates
    labels = make_targets(data.escape_times, data.in_set, iterations)
    split_generator = torch.Generator(device="cpu").manual_seed(seed)
    # randperm creates one random order for selecting both train and test rows.
    permutation = torch.randperm(
        features.shape[0],
        generator=split_generator,
    ).to(features.device)
    train_count = int((1 - test_fraction) * features.shape[0])
    # Advanced indexing with a tensor of row indices selects that subset.
    # The train and test indices are disjoint portions of the permutation.
    train_indices = permutation[:train_count]
    test_indices = permutation[train_count:]
    return (
        features[train_indices],
        features[test_indices],
        labels[train_indices],
        labels[test_indices],
    )


def prepare_uniform_data(iterations, grid_size, device):
    """Generate only the uniform Cartesian grid used for training."""
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    coordinates_a = torch.linspace(-1.5, 0.5, grid_size, device=device)
    coordinates_b = torch.linspace(-1.0, 1.0, grid_size, device=device)
    data = MandelbrotDataset(function=mandelbrot_torch)
    # torch.linspace creates evenly spaced 1D coordinate axes. The Cartesian
    # product of these axes is constructed inside MandelbrotDataset.calculate().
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
    device="cpu",
):
    """Generate independent random test points for a uniform-grid training set."""
    if test_fraction <= 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be between 0 and 1")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    test_count = max(
        1,
        int(training_point_count * test_fraction / (1 - test_fraction)),
    )
    x_test = torch.stack(
        (
            -1.5 + 2.0 * torch.rand(test_count, generator=generator),
            -1.0 + 2.0 * torch.rand(test_count, generator=generator),
        ),
        dim=1,
    ).to(device)
    y_test = calculate_point_targets(x_test, iterations)
    return x_test, y_test


def make_targets(escape_times, in_set, iterations):
    """Build normalized escape-time and membership targets."""
    # Dividing escape time by iterations keeps the regression target between
    # approximately 0 and 1 for more numerically convenient training.
    escape_times = torch.as_tensor(escape_times, dtype=torch.float32)
    in_set = torch.as_tensor(in_set, dtype=torch.float32, device=escape_times.device)
    return torch.stack(
        (
            escape_times / iterations,
            in_set,
        ),
        dim=1,
    )


def calculate_point_targets(coordinates, iterations):
    """Calculate Mandelbrot targets for paired coordinate points."""
    # The input has shape [point_count, 2]. Separate columns before combining
    # them into complex numbers and applying z = z*z + c point by point.
    coordinates = torch.as_tensor(coordinates, dtype=torch.float32)
    real_coordinates = coordinates[:, 0]
    imaginary_coordinates = coordinates[:, 1]
    complex_coordinates = torch.complex(real_coordinates, imaginary_coordinates)
    values = torch.zeros_like(complex_coordinates)
    escaped = torch.zeros(
        complex_coordinates.shape,
        dtype=torch.bool,
        device=coordinates.device,
    )
    escape_times = torch.full(
        complex_coordinates.shape,
        iterations,
        dtype=torch.int32,
        device=coordinates.device,
    )

    # Only active points are iterated; lowering iterations makes boundaries
    # coarser, while raising it improves detail at extra computational cost.
    for iteration in range(iterations):
        # torch.where keeps escaped points unchanged instead of continuing to
        # update their values. This is a vectorized if/else over all points.
        values = torch.where(
            escaped,
            values,
            values * values + complex_coordinates,
        )
        # squaring real and imaginary parts avoids calling abs on complex values
        # while testing the Mandelbrot escape radius: x*x + y*y > 2*2.
        newly_escaped = (~escaped) & (
            values.real.square() + values.imag.square() > 4
        )
        # Boolean indexing updates only the points that escaped this iteration.
        escape_times[newly_escaped] = iteration + 1
        escaped |= newly_escaped
        # .item() copies one scalar from GPU to CPU; all() is true only when
        # every point has escaped and the remaining loop would do no work.
        if escaped.all().item():
            break

    return make_targets(escape_times, ~escaped, iterations)


def evaluate_model(model, x_test, y_test, iterations, device, predictor):
    """Evaluate held-out coordinates and print regression/classification metrics."""
    # Convert test data to the model's float type and move it to the chosen
    # CPU or GPU device. The predictor may internally split this tensor into
    # smaller batches.
    test_features = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    model.eval()
    test_predictions = predictor(model, test_features)
    # Predictions and targets must share dtype/device for element-wise indexing
    # and loss calculations.
    test_targets = torch.as_tensor(
        y_test,
        dtype=torch.float32,
        device=test_predictions.device,
    )
    # The first output is normalized by iterations, so multiply errors back
    # by iterations to report MAE in the intuitive unit of Mandelbrot iterations.
    test_mse = nn.MSELoss()(test_predictions[:, 0], test_targets[:, 0]).item()
    print(f"Test escape-time MSE: {test_mse:.6f}")
    escape_time_mae = (
        (test_predictions[:, 0] - test_targets[:, 0]).abs().mean().item()
        * iterations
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
            torch.linspace(-1.5, 0.5, sample_count, device=device),
            torch.linspace(-1.0, 1.0, sample_count, device=device),
        ),
        (
            "Zoomed coordinate range",
            torch.linspace(-0.60, -0.45, sample_count, device=device),
            torch.linspace(0.510, 0.660, sample_count, device=device),
        ),
    )
    plot_results = []
    for range_name, real_coordinates, imaginary_coordinates in coordinate_ranges:
        start = time.perf_counter()
        # This call computes actual escape times directly from the Mandelbrot
        # recurrence, while the model later predicts them from coordinates.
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

        real_grid, imaginary_grid = torch.meshgrid(
            real_coordinates,
            imaginary_coordinates,
            indexing="xy",
        )
        # meshgrid returns row-major coordinate grids. reshape(-1) flattens
        # each grid, and stack pairs the real and imaginary values by row.
        coordinate_features = torch.stack(
            (real_grid.reshape(-1), imaginary_grid.reshape(-1)),
            dim=1,
        )
        predicted_outputs = predictor(
            model,
            coordinate_features,
        ).detach().cpu().numpy()
        predicted_escape_times = (
            np.clip(predicted_outputs[:, 0], 0, 1) * iterations
        ).reshape(actual_escape_times.shape)
        # reshape returns a 2D image with one escape-time value per grid cell.
        # Remove zero from the normalized prediction range before log plotting.
        predicted_escape_times = np.maximum(predicted_escape_times, 1)
        # The second model output is a membership logit. >= 0 becomes True
        # for predicted in-set points, which NumPy masks out in the plot.
        predicted_in_set_mask = (predicted_outputs[:, 1] >= 0).reshape(
            actual_escape_times.shape
        )
        # Masking in-set points separately makes the fractal boundary easier
        # to compare while retained escape times use the logarithmic color scale.
        plot_results.append(
            (
                range_name,
                real_coordinates.cpu().numpy(),
                imaginary_coordinates.cpu().numpy(),
                np.ma.masked_where(
                    in_set_mask.cpu().numpy(),
                    actual_escape_times.cpu().numpy(),
                ),
                np.ma.masked_where(predicted_in_set_mask, predicted_escape_times),
            )
        )

    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    color_map = plt.colormaps["plasma"].copy()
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
