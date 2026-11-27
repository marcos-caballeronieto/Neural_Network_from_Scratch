"""Plot the five saved MNIST confusion matrices and compare their accuracies.

Run from any directory with ``python plot_confusion_matrices.py``. The PNG is
saved beside this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


SAVE_INDIVIDUAL = False
TEST_IMAGE_COUNT = 10_000
CLASS_LABELS = np.arange(10)
COLOR_NORM = LogNorm(vmin=1, vmax=1150)
BACKGROUND_COLOR = "#ffffff"
TEXT_DARK = "#14263d"
TEXT_LIGHT = "#ffffff"

MATRICES_DIR = Path(__file__).resolve().parent
MODELS = (
    ("Cross-Entropy NN (Pure NumPy)", "confusion_matrix_cross_entropy_model.npy"),
    ("Batched NN (Pure NumPy)", "confusion_matrix_batch_cross_entropy_model.npy"),
    ("Keras Dense NN", "confusion_matrix_keras_model.npy"),
    ("PyTorch Dense NN", "confusion_matrix_pytorch_model.npy"),
    ("PyTorch CNN", "confusion_matrix_pytorch_cnn_model.npy"),
)


def load_matrix(filename: str) -> np.ndarray:
    """Load and validate a 10-class confusion matrix."""
    matrix = np.load(MATRICES_DIR / filename, allow_pickle=False)
    if matrix.shape != (10, 10):
        raise ValueError(f"{filename} must have shape (10, 10), got {matrix.shape}.")
    if not np.issubdtype(matrix.dtype, np.integer) or np.any(matrix < 0):
        raise ValueError(f"{filename} must contain non-negative integer counts.")
    if int(matrix.sum()) != TEST_IMAGE_COUNT:
        raise ValueError(
            f"{filename} must contain {TEST_IMAGE_COUNT:,} test results, "
            f"got {int(matrix.sum()):,}."
        )
    return matrix


def accuracy_percent(matrix: np.ndarray) -> float:
    """Return classification accuracy as a percentage."""
    return float(np.trace(matrix) / TEST_IMAGE_COUNT * 100)


def render_heatmap(ax: plt.Axes, matrix: np.ndarray, title: str):
    """Draw one annotated confusion matrix on the supplied axes."""
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(BACKGROUND_COLOR)
    masked_matrix = np.ma.masked_equal(matrix, 0)
    image = ax.imshow(masked_matrix, cmap=cmap, norm=COLOR_NORM)

    ax.set(
        title=title,
        xlabel="Predicted Digit",
        ylabel="True Digit",
        xticks=CLASS_LABELS,
        yticks=CLASS_LABELS,
    )
    ax.tick_params(axis="both", labelsize=8, length=0)
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="#dce4ee", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for true_digit in CLASS_LABELS:
        for predicted_digit in CLASS_LABELS:
            count = int(matrix[true_digit, predicted_digit])
            if count == 0:
                text_color = TEXT_DARK
            else:
                red, green, blue, _ = cmap(COLOR_NORM(count))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                text_color = TEXT_LIGHT if luminance < 0.5 else TEXT_DARK
            ax.text(
                predicted_digit,
                true_digit,
                f"{count}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7,
            )

    return image


def save_individual_matrices(matrices, accuracies) -> None:
    """Save each confusion matrix as a separate high-resolution PNG."""
    for (model_name, _), matrix, accuracy in zip(MODELS, matrices, accuracies):
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        image = render_heatmap(
            ax, matrix, f"{model_name} — {accuracy:.2f}%"
        )
        fig.colorbar(image, ax=ax, label="Number of images", pad=0.03)
        filename = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        fig.savefig(
            MATRICES_DIR / f"confusion_matrix_{filename}.png",
            dpi=300,
            facecolor=BACKGROUND_COLOR,
        )
        plt.close(fig)


def main() -> None:
    matrices = [load_matrix(filename) for _, filename in MODELS]
    accuracies = [accuracy_percent(matrix) for matrix in matrices]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "figure.facecolor": BACKGROUND_COLOR,
            "axes.facecolor": BACKGROUND_COLOR,
            "savefig.facecolor": BACKGROUND_COLOR,
        }
    )

    fig, axes = plt.subplots(
        2, 3, figsize=(20, 12), dpi=300, constrained_layout=True
    )
    matrix_axes = axes.flat[:5]
    for ax, (model_name, _), matrix, accuracy in zip(
        matrix_axes, MODELS, matrices, accuracies
    ):
        render_heatmap(
            ax, matrix, f"{model_name} — {accuracy:.2f}%"
        )

    accuracy_ax = axes.flat[5]
    sorted_models = sorted(
        zip((model_name for model_name, _ in MODELS), accuracies),
        key=lambda item: item[1],
    )
    names, sorted_accuracies = zip(*sorted_models)
    bars = accuracy_ax.barh(
        names,
        sorted_accuracies,
        color="#3977b8",
        height=0.66,
    )
    accuracy_ax.set_title("Test Accuracy by Model", fontweight="bold")
    accuracy_ax.set_xlabel("Test Accuracy (%)")
    accuracy_ax.set_xlim(0, max(sorted_accuracies) + 5)
    accuracy_ax.invert_yaxis()
    accuracy_ax.grid(axis="x", color="#dce4ee", linewidth=0.8)
    accuracy_ax.set_axisbelow(True)
    accuracy_ax.spines[["top", "right", "left"]].set_visible(False)
    accuracy_ax.tick_params(axis="y", length=0, labelsize=9)
    for bar, accuracy in zip(bars, sorted_accuracies):
        accuracy_ax.text(
            accuracy + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{accuracy:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=TEXT_DARK,
        )

    fig.suptitle(
        "MNIST Test-Set Confusion Matrices",
        fontsize=20,
        fontweight="bold",
    )
    output_path = MATRICES_DIR / "confusion_matrices_grid.png"
    fig.savefig(output_path, dpi=300, facecolor=BACKGROUND_COLOR)
    plt.close(fig)
    print(f"Saved {output_path}")

    if SAVE_INDIVIDUAL:
        save_individual_matrices(matrices, accuracies)


if __name__ == "__main__":
    main()
