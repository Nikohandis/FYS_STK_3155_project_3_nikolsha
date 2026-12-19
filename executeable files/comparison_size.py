"""Compare MLP depth, width, and Fourier features on the Mandelbrot dataset."""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import torch.nn as nn
from matplotlib.patches import Patch

from mandelbrot import mandelbrot_torch
from train_mandelbrot_common import (
    predict_in_batches,
    prepare_data,
    train_nn,
)
from train_mandelbrot_mlp_fourier import calculate_fourier_features


def synchronize(device):
    """Wait for CUDA work before measuring runtime."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_test_metrics(predictions, targets, iterations):
    """Calculate escape-time and in-set prediction metrics."""
    targets = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=predictions.device,
    )
    # Escape time is normalized in column 0; scale its MAE back to iterations.
    test_mse = nn.MSELoss()(predictions[:, 0], targets[:, 0]).item()
    escape_time_mae = (
        (predictions[:, 0] - targets[:, 0]).abs().mean().item() * iterations
    )

    # Column 1 is the in-set label/logit; zero is the model's decision threshold.
    actual_in_set = targets[:, 1] >= 0.5
    predicted_in_set = predictions[:, 1] >= 0
    true_positives = (actual_in_set & predicted_in_set).sum().float()
    precision = (
        true_positives / predicted_in_set.sum().clamp_min(1)
    ).item()
    recall = (
        true_positives / actual_in_set.sum().clamp_min(1)
    ).item()
    false_positives = (~actual_in_set & predicted_in_set).sum().float()
    false_negatives = (actual_in_set & ~predicted_in_set).sum().float()
    f1 = (
        2 * true_positives
        / (2 * true_positives + false_positives + false_negatives).clamp_min(1)
    ).item()
    return {
        "MSE": test_mse,
        "MAE (iterations)": escape_time_mae,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def save_results_csv(results, output):
    """Write one CSV row per depth, width, and encoding configuration."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "encoding",
                "depth",
                "width",
                "mse",
                "mae_iterations",
                "precision",
                "recall",
                "f1",
                "runtime_seconds",
            )
        )
        for result in results:
            metrics = result["metrics"]
            writer.writerow(
                (
                    "fourier" if result["fourier"] else "plain",
                    result["depth"],
                    result["width"],
                    metrics["MSE"],
                    metrics["MAE (iterations)"],
                    metrics["Precision"],
                    metrics["Recall"],
                    metrics["F1"],
                    result["runtime"],
                )
            )


def plot_results(results):
    """Plot test metrics and runtime for each model."""
    labels = [
        f"{'Fourier MLP' if result['fourier'] else 'MLP'}"
        f" - depth {result['depth']}, width {result['width']}"
        for result in results
    ]
    metric_names = (
        "MSE",
        "MAE (iterations)",
        "Precision",
        "Recall",
        "F1",
        "Runtime (seconds)",
    )
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()

    # Give each metric its own chart and use color to identify Fourier models.
    for plot_axis, metric_name in zip(axes, metric_names):
        if metric_name == "Runtime (seconds)":
            values = [result["runtime"] for result in results]
        else:
            values = [result["metrics"][metric_name] for result in results]
        colors = [
            "#EB6309" if result["fourier"] else "#500966"
            for result in results
        ]
        bars = plot_axis.barh(labels, values, color=colors)
        for bar, value in zip(bars, values):
            plot_axis.text(
                bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.4g}",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
            )
        plot_axis.set_title(metric_name)
        plot_axis.invert_yaxis()
        plot_axis.grid(axis="x", linestyle="--", alpha=0.35)
        plot_axis.set_axisbelow(True)

    figure.suptitle("MLP performance by hidden-layer depth and width")
    figure.legend(
        handles=(
            Patch(facecolor="#500966", label="MLP"),
            Patch(facecolor="#EB6309", label="MLP with Fourier features"),
        ),
        loc="lower center",
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    plt.show()


def plot_f1_heatmaps(results, depths, widths):
    """Plot F1 heatmaps for plain and Fourier MLP configurations."""
    all_f1_values = [
        result["metrics"]["F1"]
        for result in results
    ]
    color_limits = (min(all_f1_values), max(all_f1_values))

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, uses_fourier_features, title in (
        (axes[0], False, "MLP"),
        (axes[1], True, "Fourier MLP"),
    ):
        f1_values = np.full((len(depths), len(widths)), np.nan)
        for result in results:
            if result["fourier"] != uses_fourier_features:
                continue
            row = depths.index(result["depth"])
            column = widths.index(result["width"])
            f1_values[row, column] = result["metrics"]["F1"]

        image = axis.imshow(
            f1_values,
            cmap="viridis",
            vmin=color_limits[0],
            vmax=color_limits[1],
            aspect="auto",
        )
        axis.set_title(f"{title} F1")
        axis.set_xlabel("Hidden-layer width")
        axis.set_ylabel("Hidden-layer depth")
        axis.set_xticks(range(len(widths)), widths)
        axis.set_yticks(range(len(depths)), depths)

        for row in range(len(depths)):
            for column in range(len(widths)):
                axis.text(
                    column,
                    row,
                    f"{f1_values[row, column]:.3f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if f1_values[row, column]
                        < (color_limits[0] + color_limits[1]) / 2
                        else "black"
                    ),
                    fontsize=9,
                )

    figure.suptitle("F1 performance by depth and width")
    figure.colorbar(
        image,
        ax=axes,
        label="F1",
        shrink=0.85,
    )
    plt.show()


def select_best_models(results):
    """Choose the highest-ranked model in each family."""
    selected = []
    for uses_fourier_features in (False, True):
        family_results = [
            result
            for result in results
            if result["fourier"] == uses_fourier_features
        ]
        result = max(
            family_results,
            key=lambda result: (
                result["metrics"]["F1"],
                -result["metrics"]["MSE"],
            ),
        )
        model_name = "Fourier MLP" if uses_fourier_features else "MLP"
        selected.append((f"Best {model_name}", result))
    return selected


def plot_zoomed_model_outputs(
    selected_models,
    iterations,
    num_frequencies,
    device,
    inference_batch_size,
    sample_count=2160,
):
    """Plot actual and predicted escape times in a zoomed region."""
    real_coordinates = torch.linspace(
        -0.60,
        -0.45,
        sample_count,
        device=device,
    )
    imaginary_coordinates = torch.linspace(
        0.510,
        0.660,
        sample_count,
        device=device,
    )
    _, in_set_mask, actual_escape_times = mandelbrot_torch(
        real_coordinates,
        imaginary_coordinates,
        iterations,
        device,
    )

    real_grid, imaginary_grid = torch.meshgrid(
        real_coordinates,
        imaginary_coordinates,
        indexing="xy",
    )
    coordinate_features = torch.stack(
        (real_grid.reshape(-1), imaginary_grid.reshape(-1)),
        dim=1,
    )
    # Hide in-set pixels so the plots focus on escape-time patterns.
    actual_escape_times = np.ma.masked_where(
        in_set_mask.cpu().numpy(),
        actual_escape_times.cpu().numpy(),
    )
    real_coordinates = real_coordinates.cpu().numpy()
    imaginary_coordinates = imaginary_coordinates.cpu().numpy()
    color_map = plt.colormaps["plasma"].copy()
    color_map.set_bad("black")
    escape_time_norm = mcolors.LogNorm(vmin=1, vmax=iterations)

    for selection_name, model_result in selected_models:
        model = model_result["model"]
        model.eval()
        # Fourier models need the same coordinate encoding used during training.
        if model_result["fourier"]:
            model_features = calculate_fourier_features(
                coordinate_features,
                num_frequencies,
            )
        else:
            model_features = coordinate_features
        predicted_outputs = predict_in_batches(
            model,
            model_features,
            inference_batch_size,
        ).detach().cpu().numpy()
        predicted_escape_times = (
            np.clip(predicted_outputs[:, 0], 0, 1) * iterations
        ).reshape(actual_escape_times.shape)
        predicted_escape_times = np.maximum(predicted_escape_times, 1)
        predicted_in_set_mask = (predicted_outputs[:, 1] >= 0).reshape(
            actual_escape_times.shape
        )
        predicted_escape_times = np.ma.masked_where(
            predicted_in_set_mask,
            predicted_escape_times,
        )

        model_name = (
            "Fourier MLP" if model_result["fourier"] else "MLP"
        )
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))
        title = (
            f"{selection_name} ({model_name}, "
            f"depth {model_result['depth']}, "
            f"width {model_result['width']}, "
            f"F1 {model_result['metrics']['F1']:.3f})"
        )
        figure.suptitle(title)
        for axis, escape_times, plot_title in (
            (axes[0], actual_escape_times, "Actual - zoomed"),
            (axes[1], predicted_escape_times, "Predicted - zoomed"),
        ):
            plot = axis.pcolormesh(
                real_coordinates,
                imaginary_coordinates,
                escape_times,
                shading="auto",
                cmap=color_map,
                norm=escape_time_norm,
            )
            axis.set_title(plot_title)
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


def main():
    """Train and compare MLP models with different depths, widths, and features."""
    seed = 2026
    iterations = 300
    grid_size = 1024
    hidden_layer_depths = (3, 5, 10, 15)
    hidden_layer_widths = (64, 128, 256, 512)
    epochs = 25
    training_batch_size = 12288
    learning_rate = 0.0008
    num_frequencies = 10
    inference_batch_size = 8192
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = (
        Path(__file__).resolve().parent.parent
        / "comparison"
        / "depth_width_comparison.csv"
    )

    print(f"Preparing shared dataset on {device}...")
    # Reuse one train/test split so every model is evaluated on the same data.
    (
        training_features,
        test_features,
        training_targets,
        test_targets_array,
    ) = prepare_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
        test_fraction=0.2,
    )
    test_targets = torch.as_tensor(
        test_targets_array,
        dtype=torch.float32,
    ).cpu()
    results = []

    for hidden_layer_count in hidden_layer_depths:
        for hidden_layer_width in hidden_layer_widths:
            for uses_fourier_features in (False, True):
                model_name = (
                    "MLP with Fourier features"
                    if uses_fourier_features
                    else "MLP"
                )
                print(
                    f"\n{model_name}, depth {hidden_layer_count}, "
                    f"width {hidden_layer_width}"
                )

                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)

                synchronize(device)
                start_time = time.perf_counter()
                if uses_fourier_features:
                    model_training_features = calculate_fourier_features(
                        training_features,
                        num_frequencies,
                    )
                    model_test_features = calculate_fourier_features(
                        test_features,
                        num_frequencies,
                    )
                else:
                    model_training_features = training_features
                    model_test_features = test_features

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
                    xtest=model_test_features,
                    ytest=test_targets_array,
                )

                test_features_on_device = torch.as_tensor(
                    model_test_features,
                    dtype=torch.float32,
                    device=device,
                )
                predictions = predict_in_batches(
                    model,
                    test_features_on_device,
                    inference_batch_size,
                )
                metrics = evaluate_test_metrics(predictions, test_targets, iterations)
                synchronize(device)
                runtime = time.perf_counter() - start_time

                print(
                    f"Test escape-time MSE: {metrics['MSE']:.6f}\n"
                    f"Test escape-time MAE: {metrics['MAE (iterations)']:.2f} iterations\n"
                    f"In-set precision: {metrics['Precision']:.3f}; "
                    f"recall: {metrics['Recall']:.3f}; F1: {metrics['F1']:.3f}\n"
                    f"Runtime (feature prep, training, and test evaluation): "
                    f"{runtime:.2f} seconds"
                )
                results.append(
                    {
                        "depth": hidden_layer_count,
                        "width": hidden_layer_width,
                        "fourier": uses_fourier_features,
                        "metrics": metrics,
                        "runtime": runtime,
                        "model": model,
                    }
                )
                save_results_csv(results, output)
                del model_training_features
                del model_test_features, test_features_on_device, predictions

    print(f"\nResults saved to {output}")
    plot_results(results)
    plot_zoomed_model_outputs(
        select_best_models(results),
        iterations=iterations,
        num_frequencies=num_frequencies,
        device=device,
        inference_batch_size=inference_batch_size,
    )
    plot_f1_heatmaps(
        results,
        depths=list(hidden_layer_depths),
        widths=list(hidden_layer_widths),
    )


if __name__ == "__main__":
    main()
