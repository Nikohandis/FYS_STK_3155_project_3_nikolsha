import torch
import torch.nn as nn

from train_mandelbrot_common import (
    evaluate_model,
    plot_model_output,
    predict_in_batches,
    prepare_data,
    prepare_uniform_test_data,
    prepare_uniform_data,
    train_NN,
)


def calculate_fourier_features(coordinates, num_frequencies=8):
    """Encode coordinate pairs with powers-of-two sine and cosine bands."""
    coordinates = torch.as_tensor(coordinates, dtype=torch.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must be a 2D matrix of coordinate pairs")
    if num_frequencies <= 0:
        raise ValueError("num_frequencies must be positive")

    frequencies = 2 ** torch.arange(
        num_frequencies,
        dtype=coordinates.dtype,
        device=coordinates.device,
    )
    angles = 2 * torch.pi * coordinates.unsqueeze(-1) * frequencies
    return torch.cat(
        (
            coordinates,
            torch.sin(angles).flatten(start_dim=1),
            torch.cos(angles).flatten(start_dim=1),
        ),
        dim=1,
    )


uniform_data = False
test_fraction = 0.2


def main():
    """Prepare data, train the model, evaluate it, and plot escape times."""
    # Set reproducible training and plotting parameters.
    seed = 2026
    iterations = 300
    grid_size = 2048
    inference_batch_size = 8192
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_frequencies = 10

    # Generate the training and test sets.
    if uniform_data:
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
    else:
        x_train, x_test, y_train, y_test = prepare_data(
            seed=seed,
            iterations=iterations,
            grid_size=grid_size,
            device=device,
            test_fraction=test_fraction,
        )

    x_train_fourier = calculate_fourier_features(x_train, num_frequencies)
    x_test_fourier = calculate_fourier_features(x_test, num_frequencies)

    def predict_fourier_in_batches(current_model, coordinates):
        features = calculate_fourier_features(coordinates, num_frequencies)
        return predict_in_batches(
            current_model,
            features,
            inference_batch_size,
        )

    # Train and evaluate the model.
    model = train_NN(

        x_train_fourier,
        y_train,
        hidden_sizes=(256, 256, 256, 256, 256, 256, 256, 256, 256, 256),
        activation_functions=(nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU, nn.SiLU),
        batch_size=12288,
        epochs=20,
        device=device,
        learning_rate=0.0015,
        loss_function=nn.MSELoss,
        optimizer_class=torch.optim.Adam,
        test_epoch=True,
        xtest=x_test_fourier,
        ytest=y_test,
    )
    evaluate_model(
        model,
        x_test,
        y_test,
        iterations=iterations,
        device=device,
        predictor=predict_fourier_in_batches,
    )

    # Compare predicted and actual escape-time plots.
    plot_model_output(
        model,
        iterations,
        sample_count=2048,
        device=device,
        predictor=predict_fourier_in_batches,
    )


if __name__ == "__main__":
    main()
