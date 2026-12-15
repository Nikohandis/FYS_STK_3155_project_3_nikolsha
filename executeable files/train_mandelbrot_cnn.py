import torch
import torch.nn as nn

from train_mandelbrot_common import (
    evaluate_model,
    plot_model_output,
    predict_coordinates,
    prepare_uniform_test_data,
    prepare_uniform_data,
    train_CNN,
)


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
