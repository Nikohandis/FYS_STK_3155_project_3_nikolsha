"""Compare one Fourier-feature MLP across training-grid sizes."""

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

from comparison_size import evaluate_test_metrics, synchronize
from train_mandelbrot_common import (
    predict_in_batches,
    prepare_data,
    prepare_uniform_test_data,
    train_nn,
)
from train_mandelbrot_mlp_fourier import calculate_fourier_features


def check_test_overlap(test_coordinates, grid_sizes, seed):
    """Reject test points that could occur in any training grid."""
    test_coordinates = test_coordinates.cpu()
    for grid_size in grid_sizes:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        real_axis = -1.5 + 2.0 * torch.rand(grid_size, generator=generator)
        imaginary_axis = -1.0 + 2.0 * torch.rand(grid_size, generator=generator)
        overlap = (
            torch.isin(test_coordinates[:, 0], real_axis)
            & torch.isin(test_coordinates[:, 1], imaginary_axis)
        )
        if overlap.any().item():
            raise ValueError(f"Test points overlap the grid of size {grid_size}")


def run_case(grid_size, epochs, test_features, test_targets, device):
    """Train and evaluate the Fourier model for one training-grid size."""
    seed = 2026
    iterations = 300
    training_features, unused_features, training_targets, unused_targets = prepare_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
        test_fraction=0.2,
    )
    del unused_features, unused_targets
    training_count = training_features.shape[0]
    training_features = calculate_fourier_features(training_features, 10)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    synchronize(device)
    start = time.perf_counter()
    model = train_nn(
        training_features,
        training_targets,
        hidden_sizes=(256,) * 10,
        activation_functions=(nn.SiLU,) * 10,
        batch_size=12288,
        epochs=epochs,
        device=device,
        learning_rate=0.0015,
        loss_function=nn.MSELoss,
        optimizer_class=torch.optim.Adam,
    )
    synchronize(device)
    runtime = time.perf_counter() - start

    model.eval()
    predictions = predict_in_batches(model, test_features, 8192)
    metrics = evaluate_test_metrics(predictions, test_targets, iterations)
    predicted_in_set = predictions[:, 1] >= 0
    actual_in_set = test_targets[:, 1].cpu() >= 0.5
    accuracy = (predicted_in_set == actual_in_set).float().mean().item()
    return {
        "grid_size": grid_size,
        "training_points": training_count,
        "mse": metrics["MSE"],
        "mae_iterations": metrics["MAE (iterations)"],
        "precision": metrics["Precision"],
        "recall": metrics["Recall"],
        "f1": metrics["F1"],
        "accuracy": accuracy,
        "training_seconds": runtime,
    }


def main():
    grid_sizes = (512, 1024, 2048, 4096)
    iterations = 300
    seed = 2026
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(__file__).resolve().parent.parent / "comparison" / "training_data_comparison.csv"
    print(f"Using {device}; preparing a shared independent test set.", flush=True)
    test_coordinates, test_targets = prepare_uniform_test_data(
        seed=seed + 1,
        iterations=iterations,
        training_point_count=int(0.8 * 1024**2),
        test_fraction=0.2,
        device=device,
    )
    check_test_overlap(test_coordinates, grid_sizes, seed)
    test_features = calculate_fourier_features(test_coordinates, 10)
    print(f"Test points: {len(test_targets):,}", flush=True)

    results = []
    for grid_size in grid_sizes:
        print(f"\nTraining grid size {grid_size}", flush=True)
        result = run_case(grid_size, 25, test_features, test_targets, device)
        results.append(result)
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=result.keys())
            writer.writeheader()
            writer.writerows(results)
    print("\nGrid | Training points | MSE | MAE | Precision | Recall | F1 | Accuracy | Training time")
    for result in results:
        print(
            f"{result['grid_size']:>5} | {result['training_points']:>10,} | "
            f"{result['mse']:.6f} | {result['mae_iterations']:.2f} | "
            f"{result['precision']:.3f} | {result['recall']:.3f} | "
            f"{result['f1']:.3f} | {result['accuracy']:.3f} | "
            f"{result['training_seconds']:.2f}s",
        )
    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
