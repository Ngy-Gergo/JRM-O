"""Collect the test results of all trainings into a few tables (CSV), only from the saved files.

A group is one kind of training (set, classes, network, epochs and special options); its repetitions are
the five folds, or the five seeds of the image split. In the five folds every car is a test car exactly
once, so the uncertainty comes from drawing the 64 cars again (bootstrap), not the images.
"""

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.dataset import DATA_DIR  # noqa: E402
from src.training.evaluate import result_path  # noqa: E402
from src.training.evaluate_all import CHECKPOINTS, TEST_SETS  # noqa: E402
from src.training.experiments import best_validation, read_blocks, run_folder  # noqa: E402
from src.training.metrics import angle_errors  # noqa: E402

BOOTSTRAPS = 10000
METRICS = ("balanced_accuracy", "accuracy", "macro_precision", "macro_f1", "median_angle_error_deg",
           "opposite_share", "neighbour_share")
BOUNDARY_LIMITS = (0, 5, 10, 15, 20, 45)
GROUP = ("train_set", "classes", "network", "epochs", "option")
KEY = (*GROUP, "test_set", "checkpoint")


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, rows[0])
        writer.writeheader()
        writer.writerows({name: round(value, 6) if isinstance(value, float) else value
                          for name, value in row.items()} for row in rows)
    print(f"[Done] {path} ({len(rows)} rows)")


def special_option(run_name):
    """Return the part of the name that is not a plain fold: 15cars, 960images, imagesplit, or nothing."""
    found = re.search(r"_(\d+cars|\d+images|imagesplit)_", run_name)
    return found[1] if found else ""


def boundary_distances(yaws, class_count):
    """Return how far each angle is from the nearest boundary of two classes, in degrees."""
    width = 360 / class_count
    from_boundary = (np.asarray(yaws) + width / 2) % width
    return np.minimum(from_boundary, width - from_boundary)


def read_result(folder, test_set, checkpoint):
    """Return the settings, the metrics and the predictions of one tested network."""
    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    path = result_path(folder, test_set, checkpoint)
    metrics = json.loads(path.read_text(encoding="utf-8"))
    names = settings["class_names"]
    rows = read_csv(path.with_suffix(".csv"))
    data = {
        "cars": np.array([row["model_name"] for row in rows]),
        "yaws": np.array([float(row["yaw_deg"]) for row in rows]),
        "true": np.array([names.index(row["true_class"]) for row in rows]),
        "predicted": np.array([names.index(row["predicted_class"]) for row in rows]),
    }
    difference = (data["predicted"] - data["true"]) % len(names)
    metrics["opposite_share"] = float((difference == len(names) // 2).mean())
    metrics["neighbour_share"] = float(((difference == 1) | (difference == len(names) - 1)).mean())
    # The saved metrics must follow from the saved predictions.
    assert metrics["images"] == len(rows)
    assert abs(metrics["accuracy"] - (difference == 0).mean()) < 1e-9
    assert abs(metrics["median_angle_error_deg"]
               - np.median(angle_errors(data["yaws"], data["predicted"], len(names)))) < 1e-9
    key = {"train_set": settings["set"], "classes": len(names), "network": settings["network"],
           "epochs": settings["epochs"], "option": special_option(folder.name),
           "test_set": test_set, "checkpoint": checkpoint}
    return key, settings, metrics, data


def car_accuracies(results):
    """Return the share of correct images of every car, over all repetitions."""
    correct, images = Counter(), Counter()
    for _, _, data in results:
        for car, right in zip(data["cars"], data["true"] == data["predicted"]):
            correct[car] += int(right)
            images[car] += 1
    return {car: correct[car] / images[car] for car in sorted(images)}


def interval(values):
    """Return the 95% interval of the average, if the cars are drawn again and again."""
    picks = np.random.default_rng(42).integers(len(values), size=(BOOTSTRAPS, len(values)))
    return [float(limit) for limit in np.percentile(np.asarray(values)[picks].mean(axis=1), (2.5, 97.5))]


def learning_rate_rows(epochs, runs_dir):
    """Return the validation result of every tried learning rate."""
    rows = []
    for name, runs in read_blocks(epochs, runs_dir).items():
        if not name.startswith("learning rates"):
            continue
        for run in runs:
            accuracy, loss = best_validation(run_folder(run, runs_dir))
            rows.append({"set": run["set"], "network": run["network"], "learning_rate": run["learning_rate"],
                         "val_accuracy": accuracy, "val_loss": -loss, "chosen": 0})
    best = {}
    for row in rows:
        key, value = (row["set"], row["network"]), (row["val_accuracy"], -row["val_loss"])
        if key not in best or value > best[key][0]:
            best[key] = value, row
    for _, row in best.values():
        row["chosen"] = 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--runs-dir", type=Path, default=DATA_DIR / "training_runs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/synthetic")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    blocks = read_blocks(args.epochs, args.runs_dir)
    folders = sorted({run_folder(run, args.runs_dir) for name, runs in blocks.items()
                      if not name.startswith("learning rates") for run in runs})
    groups, run_rows = defaultdict(list), []
    for folder in folders:
        history = read_csv(folder / "epochs.csv")
        best_epoch = max(history, key=lambda row: (float(row["val_accuracy"]), -float(row["val_loss"])))
        for checkpoint in CHECKPOINTS:
            for test_set in TEST_SETS:
                if not (folder / f"{checkpoint}.pt").exists():
                    continue
                key, settings, metrics, data = read_result(folder, test_set, checkpoint)
                groups[tuple(key.values())].append((settings, metrics, data))
                run_rows.append({
                    "run": folder.name, **key, "fold": settings["fold"], "seed": settings["seed"],
                    "learning_rate": settings["learning_rate"], "best_epoch": int(best_epoch["epoch"]),
                    "val_accuracy": float(best_epoch["val_accuracy"]), "images": metrics["images"],
                    **{name: metrics[name] for name in METRICS},
                })
    write_csv(args.output_dir / "runs.csv", run_rows)
    write_csv(args.output_dir / "learning_rates.csv", learning_rate_rows(args.epochs, args.runs_dir))

    summary, class_rows, confusion_rows, car_rows, boundary_rows = [], [], [], [], []
    for group, results in groups.items():
        key = dict(zip(KEY, group))
        cars = car_accuracies(results)
        low, high = interval(list(cars.values()))
        row = key | {"repetitions": len(results), "images": sum(metrics["images"] for _, metrics, _ in results),
                     "cars": len(cars), "learning_rates": " ".join(sorted({f"{s['learning_rate']:g}" for s, _, _ in results}))}
        for name in METRICS:
            values = [metrics[name] for _, metrics, _ in results]
            row |= {f"{name}_mean": statistics.mean(values),
                    f"{name}_sd": statistics.stdev(values) if len(values) > 1 else ""}
        summary.append(row | {"accuracy_low_95": low, "accuracy_high_95": high})

        names = results[0][0]["class_names"]
        confusion = sum(np.array(metrics["confusion_matrix"]) for _, metrics, _ in results)
        for index, name in enumerate(names):
            values = [metrics["classes"][name]["accuracy"] for _, metrics, _ in results]
            class_rows.append(key | {"class": name, "images": int(confusion[index].sum()),
                                     "accuracy_mean": statistics.mean(values),
                                     "accuracy_sd": statistics.stdev(values) if len(values) > 1 else ""})
            confusion_rows += [key | {"true_class": name, "predicted_class": other, "images": int(number)}
                               for other, number in zip(names, confusion[index])]
        car_rows += [key | {"car": car, "accuracy": accuracy} for car, accuracy in cars.items()]

        distances = np.concatenate([boundary_distances(data["yaws"], key["classes"]) for _, _, data in results])
        wrong = np.concatenate([data["true"] != data["predicted"] for _, _, data in results])
        for start, end in zip(BOUNDARY_LIMITS, BOUNDARY_LIMITS[1:]):
            here = (distances >= start) & (distances < end if end < 45 else distances <= end)
            if here.any():
                boundary_rows.append(key | {"from_deg": start, "to_deg": end, "images": int(here.sum()),
                                            "wrong": int(wrong[here].sum())})
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "classes.csv", class_rows)
    write_csv(args.output_dir / "confusion.csv", confusion_rows)
    write_csv(args.output_dir / "cars.csv", car_rows)
    write_csv(args.output_dir / "boundary.csv", boundary_rows)

    # Differences of every two groups that were tested on the same cars and classes, car by car.
    differences = []
    plain = {group: car_accuracies(results) for group, results in groups.items() if group[4] != "imagesplit"}
    for first in plain:
        for second in plain:
            changed = [name for name, a, b in zip(KEY, first, second) if a != b]
            # best_32 exists only in some folds, so such a group may have fewer cars than the other.
            same_cars = plain[first].keys() == plain[second].keys()
            if first < second and same_cars and len(changed) == 1 and changed[0] not in ("classes", "test_set"):
                values = [plain[second][car] - plain[first][car] for car in plain[first]]
                low, high = interval(values)
                differences.append(dict(zip(KEY, first)) | {
                    "changed": changed[0], "first": first[KEY.index(changed[0])], "second": second[KEY.index(changed[0])],
                    "second_minus_first": statistics.mean(values), "low_95": low, "high_95": high,
                })
    write_csv(args.output_dir / "differences.csv", differences)


if __name__ == "__main__":
    main()
