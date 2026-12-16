import torch
import torch.nn as nn

from train_mandelbrot_common import (
    evaluate_model,
    format_classification_metrics,
    plot_model_output,
    prepare_uniform_test_data,
    prepare_uniform_data,
)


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
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.SiLU(),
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
    patch_spacing = 2.0 / (grid_size - 1)

    for epoch in range(epochs):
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


test_fraction = 0.2


def main():
    """Prepare data, train the model, evaluate it, and plot escape times."""
    # Set reproducible training and plotting parameters.
    seed = 2026
    iterations = 300
    grid_size = 2048
    inference_batch_size = 8192
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate the training and test sets.
    x_train, y_train = prepare_uniform_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
    )
    x_test, y_test = prepare_uniform_test_data(
        seed=seed,
        iterations=iterations,
        training_point_count=x_train.shape[0],
        test_fraction=test_fraction,
    )

    # Train and evaluate the model.
    model = train_CNN(
        x_train,
        y_train,
        batch_size=4096,
        epochs=20,
        device=device,
        learning_rate=0.0015,
        loss_function=nn.MSELoss,
        optimizer_class=torch.optim.Adam,
        grid_size=grid_size,
        test_epoch=True,
        xtest=x_test,
        ytest=y_test,
    )
    evaluate_model(
        model,
        x_test,
        y_test,
        iterations=iterations,
        device=device,
        predictor=lambda current_model, features: predict_coordinates(
            current_model,
            features,
            batch_size=inference_batch_size,
            grid_size=grid_size,
        ),
    )

    # Compare predicted and actual escape-time plots.
    # NOTE!
    # Predict function needs to be different since
    # CNN takes uniformly sampled image as input,
    # while the MLP only takes single real/imaginary
    # values as input and predicts without context
    plot_model_output(
        model,
        iterations,
        sample_count=2048,
        device=device,
        predictor=lambda current_model, features: predict_coordinates(
            current_model,
            features,
            batch_size=inference_batch_size,
            grid_size=grid_size,
        ),
    )


if __name__ == "__main__":
    main()
