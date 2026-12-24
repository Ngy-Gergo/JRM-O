"""Test a trained network on the test cars of its fold, and save the prediction of every image.

The predictions are enough to calculate any metric later without the network.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.config import SETS_DIR  # noqa: E402
from src.generation.label_utils import CLASS_NAMES  # noqa: E402
from src.training.dataset import DATA_DIR, OrientationDataset, fixed_batches  # noqa: E402
from src.training.metrics import calculate_metrics  # noqa: E402
from src.training.network import create_network, predict  # noqa: E402

BATCH_SIZE = 64


def load_network(run_dir, checkpoint, settings, device):
    saved = torch.load(run_dir / f"{checkpoint}.pt", map_location=device, weights_only=True)
    network = create_network(settings["network"], len(settings["class_names"]), pretrained=False)
    network.load_state_dict(saved["network"])
    return network.to(device)


def write_predictions(path, rows, settings, classes, probabilities):
    """Write one line per image: what it shows, and the probability of every class."""
    names = settings["class_names"]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["relative_path", "model_name", "fold", "seed", "yaw_deg", "true_class", "predicted_class",
                         *(f"p_{name}" for name in names)])
        for row, true_class, values in zip(rows, classes, probabilities, strict=True):
            writer.writerow([
                row["relative_path"], row["model_name"], settings["fold"], settings["seed"], row["yaw_deg"],
                names[true_class], names[values.argmax()], *(f"{value:.6f}" for value in values),
            ])


def result_path(run_dir, set_name, checkpoint):
    return run_dir / f"test_{set_name}_{checkpoint}.json"


def evaluate(run_dir, set_name, checkpoint="best", data_dir=DATA_DIR):
    """Test one saved network on one set, write the predictions and the metrics, and return the metrics."""
    settings = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics_path = result_path(run_dir, set_name, checkpoint)
    if metrics_path.exists():
        sys.exit(f"[Error] {metrics_path} already exists. Finished results are never overwritten.")
    if not (run_dir / "last.pt").exists():
        sys.exit(f"[Error] The training of {run_dir} is not finished.")
    names = settings["class_names"]
    if names != list(CLASS_NAMES[len(names)]):
        sys.exit("[Error] The order of the classes has changed since the training.")

    # The cars come from the run, so a changed folds.csv cannot put a training car into the test.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = OrientationDataset(
        set_name, settings["cars"]["test"], "test", len(names), data_dir, settings["image_split_seed"]
    )
    network = load_network(run_dir, checkpoint, settings, device)
    outputs, classes = predict(network, fixed_batches(images, BATCH_SIZE), device)

    probabilities = outputs.double().softmax(1).numpy()
    write_predictions(metrics_path.with_suffix(".csv"), images.rows, settings, classes.tolist(), probabilities)
    yaws = [float(row["yaw_deg"]) for row in images.rows]
    metrics = calculate_metrics(yaws, classes.numpy(), probabilities.argmax(1), names)
    temporary = metrics_path.with_suffix(".tmp")  # an existing result is always complete
    temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary.replace(metrics_path)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--set", required=True, choices=sorted(path.stem for path in SETS_DIR.glob("*.json")))
    parser.add_argument("--checkpoint", choices=("best", "best_32", "last"), default="best")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    metrics = evaluate(args.run_dir, args.set, args.checkpoint, args.data_dir)
    print(f"{args.set}: balanced accuracy {metrics['balanced_accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}, "
          f"median angle error {metrics['median_angle_error_deg']:.1f} degrees")
    print(f"[Done] {result_path(args.run_dir, args.set, args.checkpoint)}")


if __name__ == "__main__":
    main()
