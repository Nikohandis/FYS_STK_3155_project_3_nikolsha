import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from train_mandelbrot_common import prepare_data


def main():
    """Train torch logistic regression and plot the learned set boundary."""
    seed = 2026
    iterations = 300
    grid_size = 1024 * 4
    inference_batch_size = 8192
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_train, x_test, y_train, y_test = prepare_data(
        seed=seed,
        iterations=iterations,
        grid_size=grid_size,
        device=device,
    )

    train_features = torch.tensor(x_train, dtype=torch.float32, device=device)
    train_labels = torch.tensor(y_train[:, 1], dtype=torch.float32, device=device)
    test_features = torch.tensor(x_test, dtype=torch.float32, device=device)
    test_labels = torch.tensor(y_test[:, 1], dtype=torch.float32, device=device)

    # Logistic regression has no hidden layers. The linear logits are converted
    # to probabilities by sigmoid inside BCEWithLogitsLoss.
    model = nn.Linear(2, 1).to(device)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    batch_size = 4096
    epochs = 20
    progress_width = 30
    for epoch in range(epochs):
        sample_order = torch.randperm(train_features.shape[0], device=device)
        for batch_start in range(0, train_features.shape[0], batch_size):
            batch_indices = sample_order[batch_start:batch_start + batch_size]
            logits = model(train_features[batch_indices]).squeeze(1)
            loss = loss_function(logits, train_labels[batch_indices])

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

    model.eval()
    with torch.inference_mode():
        test_logits = model(test_features).squeeze(1)
        test_predictions = test_logits >= 0

    true_positives = ((test_labels >= 0.5) & test_predictions).sum().item()
    false_positives = ((test_labels < 0.5) & test_predictions).sum().item()
    false_negatives = ((test_labels >= 0.5) & ~test_predictions).sum().item()
    true_negatives = ((test_labels < 0.5) & ~test_predictions).sum().item()
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    accuracy = (
        (true_positives + true_negatives)
        / max(1, true_positives + true_negatives + false_positives + false_negatives)
    )
    print(
        f"Test accuracy: {accuracy:.3f}; "
        f"in-set precision: {precision:.3f}; recall: {recall:.3f}"
    )

    # Plot the probability surface. The black contour is the 50% decision boundary.
    sample_count = 1024
    real_coordinates = np.linspace(-1.5, 0.5, sample_count, dtype=np.float32)
    imaginary_coordinates = np.linspace(-1.0, 1.0, sample_count, dtype=np.float32)
    real_grid, imaginary_grid = np.meshgrid(real_coordinates, imaginary_coordinates)
    plot_features = np.column_stack((real_grid.ravel(), imaginary_grid.ravel()))
    plot_probabilities = []

    with torch.inference_mode():
        plot_tensor = torch.tensor(plot_features, dtype=torch.float32, device=device)
        for start in range(0, plot_tensor.shape[0], inference_batch_size):
            logits = model(plot_tensor[start:start + inference_batch_size]).squeeze(1)
            plot_probabilities.append(torch.sigmoid(logits).cpu())

    probability_grid = torch.cat(plot_probabilities).numpy().reshape(real_grid.shape)

    figure, axis = plt.subplots(figsize=(8, 7))
    probability_plot = axis.pcolormesh(
        real_coordinates,
        imaginary_coordinates,
        probability_grid,
        shading="auto",
        cmap="coolwarm",
        vmin=0,
        vmax=1,
    )
    axis.contour(
        real_coordinates,
        imaginary_coordinates,
        probability_grid,
        levels=[0.5],
        colors="black",
        linewidths=1,
    )
    axis.set_title("Torch logistic-regression membership probability")
    axis.set_xlabel("Real axis")
    axis.set_ylabel("Imaginary axis")
    axis.set_aspect("equal")
    figure.colorbar(probability_plot, ax=axis, label="Predicted in-set probability")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
