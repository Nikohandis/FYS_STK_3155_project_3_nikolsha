"""Compare L1 and L2 regularization for plain and Fourier-feature MLPs."""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from train_mandelbrot_common import (
    predict_in_batches,
    prepare_data,
    train_nn,
)
from train_mandelbrot_mlp_fourier import calculate_fourier_features
import numpy as np


def synchronize(device):
    """Wait for queued CUDA work before measuring elapsed time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_test_metrics(predictions, targets, iterations):
    """Calculate escape-time and in-set prediction metrics."""
    targets = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=predictions.device,
    )
    test_mse = nn.MSELoss()(predictions[:, 0], targets[:, 0]).item()
    escape_time_mae = (
        (predictions[:, 0] - targets[:, 0]).abs().mean().item() * iterations
    )

    actual_in_set = targets[:, 1] >= 0.5
    predicted_in_set = predictions[:, 1] >= 0
    true_positives = (actual_in_set & predicted_in_set).sum().float()
    false_positives = (~actual_in_set & predicted_in_set).sum().float()
    false_negatives = (actual_in_set & ~predicted_in_set).sum().float()
    true_negatives = (~actual_in_set & ~predicted_in_set).sum().float()
    f1 = (
        2 * true_positives
        / (2 * true_positives + false_positives + false_negatives).clamp_min(1)
    ).item()
    accuracy = (
        (true_positives + true_negatives)
        / (
            true_positives
            + true_negatives
            + false_positives
            + false_negatives
        ).clamp_min(1)
    ).item()
    return {
        "MSE": test_mse,
        "MAE (iterations)": escape_time_mae,
        "F1": f1,
        "Accuracy": accuracy,
    }


def save_results_csv(results, output):
    """Write one CSV row per encoding, penalty, and lambda value."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "encoding",
                "penalty",
                "lambda",
                "mse",
                "mae_iterations",
                "f1",
                "accuracy",
                "runtime_seconds",
            )
        )
        for result in results:
            metrics = result["metrics"]
            writer.writerow(
                (
                    "fourier" if result["fourier"] else "plain",
                    result["regularization"],
                    result["lambda"],
                    metrics["MSE"],
                    metrics["MAE (iterations)"],
                    metrics["F1"],
                    metrics["Accuracy"],
                    result["runtime"],
                )
            )


def plot_results(results, lambda_values):
    """Plot four held-out metrics over regularization strength."""
    metrics = (
        ("MSE", "Escape-time MSE (normalized)"),
        ("MAE (iterations)", "Escape-time MAE (iterations)"),
        ("F1", "In-set classification F1"),
        ("Accuracy", "In-set classification accuracy"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    lambda_positions = list(range(len(lambda_values)))
    lambda_labels = [
        "0 (none)" if value == 0 else f"{value:.0e}"
        for value in lambda_values
    ]
    line_styles = {"l1": "-", "l2": "--"}
    colors = {False: "#500966", True: "#EB6309"}

    for axis, (metric_name, title) in zip(axes, metrics):
        for uses_fourier_features in (False, True):
            for regularization_type in ("l1", "l2"):
                matching_results = sorted(
                    (
                        result
                        for result in results
                        if result["fourier"] == uses_fourier_features
                        and result["regularization"] == regularization_type
                    ),
                    key=lambda result: result["lambda"],
                )
                axis.plot(
                    lambda_positions,
                    [
                        result["metrics"][metric_name]
                        for result in matching_results
                    ],
                    color=colors[uses_fourier_features],
                    linestyle=line_styles[regularization_type],
                    marker="o",
                    label=(
                        f"{'Fourier MLP' if uses_fourier_features else 'MLP'}"
                        f" - {regularization_type.upper()}"
                    ),
                )

        axis.set_title(title)
        axis.set_xlabel("Regularization lambda (0 = no regularization)")
        axis.set_xticks(lambda_positions, lambda_labels)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.legend()

    figure.suptitle("L1/L2 regularization: width 512, depth 15") #static text
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":

    """Train and compare regularized MLPs with and without Fourier features."""
    seed = 2026
    iterations = 300
    grid_size = 1024
    hidden_layer_width = 512
    hidden_layer_count = 15
    epochs = 15
    training_batch_size = 8192
    inference_batch_size = 8192
    learning_rate = 0.0008
    num_frequencies = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = (
        Path(__file__).resolve().parent.parent
        / "comparison"
        / "regularization_comparison.csv"
    )

    lambda_values = np.concatenate(
        ([0.0], np.logspace(-12, -9, num=4))
    )

    print(f"Preparing shared dataset on {device}...")
    (
        training_features,
        test_features,
        training_targets,
        test_targets,
    ) = prepare_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
        test_fraction=0.2,
    )
    test_targets = test_targets.cpu()
    features_by_encoding = {
        False: (training_features, test_features),
        True: (
            calculate_fourier_features(training_features, num_frequencies),
            calculate_fourier_features(test_features, num_frequencies),
        ),
    }
    results = []
    run_count = 2 * 2 * len(lambda_values)
    run_number = 0

    for uses_fourier_features in (False, True):
        model_training_features, model_test_features = features_by_encoding[
            uses_fourier_features
        ]
        for regularization_type in ("l1", "l2"):
            for regularization_lambda in lambda_values:
                run_number += 1
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)

                print(
                    f"\n[{run_number}/{run_count}] "
                    f"{'Fourier MLP' if uses_fourier_features else 'MLP'}, "
                    f"{regularization_type.upper()}, "
                    f"lambda={regularization_lambda:g}"
                )
                synchronize(device)
                start_time = time.perf_counter()
                model = train_nn(
                    model_training_features,
                    training_targets,
                    hidden_sizes=(hidden_layer_width,) * hidden_layer_count,
                    activation_functions=(nn.SiLU,) * hidden_layer_count,
                    batch_size=training_batch_size,
                    epochs=epochs,
                    device=device,
                    learning_rate=learning_rate,
                    loss_function=nn.MSELoss,
                    optimizer_class=torch.optim.Adam,
                    regularization_type=regularization_type,
                    regularization_lambda=regularization_lambda,
                )
                predictions = predict_in_batches(
                    model,
                    model_test_features,
                    inference_batch_size,
                )
                metrics = evaluate_test_metrics(
                    predictions,
                    test_targets,
                    iterations,
                )
                synchronize(device)
                runtime = time.perf_counter() - start_time
                print(
                    f"Test MSE: {metrics['MSE']:.6f}; "
                    f"MAE: {metrics['MAE (iterations)']:.2f} iterations; "
                    f"F1: {metrics['F1']:.3f}; "
                    f"accuracy: {metrics['Accuracy']:.3f}; "
                    f"runtime: {runtime:.2f}s"
                )
                results.append(
                    {
                        "fourier": uses_fourier_features,
                        "regularization": regularization_type,
                        "lambda": regularization_lambda,
                        "metrics": metrics,
                        "runtime": runtime,
                    }
                )
                save_results_csv(results, output)
                del model, predictions

    print(f"\nResults saved to {output}")
    plot_results(results, lambda_values=lambda_values)

