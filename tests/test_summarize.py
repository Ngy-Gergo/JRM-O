"""Tests of the tables made from the saved test results."""

import csv
import json

import numpy as np
import pytest

from src.generation.label_utils import CLASS_NAMES, yaw_to_label
from src.training import experiments, summarize
from src.training.evaluate import result_path, write_predictions
from src.training.metrics import calculate_metrics
from src.training.summarize import boundary_distances, interval, special_option

NAMES = list(CLASS_NAMES[4])
YAWS = [2, 44, 90, 130, 180, 200, 270, 314]
BLOCKS = [
    {"name": "learning rates", "set": ["full"], "classes": [4], "fold": [0], "network": ["resnet18"],
     "learning_rate": [0.0001, 0.0003]},
    {"name": "sets", "set": ["full", "light"], "classes": [4], "fold": [0, 1], "network": ["resnet18"]},
]


def test_small_helpers():
    assert boundary_distances([0, 44, 46, 359, 225], 4).tolist() == [45, 1, 1, 44, 0]
    assert boundary_distances([11.25, 22.5, 12.25], 16).tolist() == [0, 11.25, 1]
    assert special_option("full_4classes_resnet18_fold0_15cars_lr0.0001_32epochs_seed42") == "15cars"
    assert special_option("full_4classes_resnet18_fold0_960images_lr0.0001_32epochs_seed42") == "960images"
    assert special_option("full_4classes_resnet18_imagesplit_lr0.0001_32epochs_seed1") == "imagesplit"
    assert special_option("no_background_16classes_swin_t_fold0_lr0.0001_64epochs_seed42") == ""
    low, high = interval([0.0, 1.0] * 32)
    assert low == pytest.approx(0.375, abs=0.02) and high == pytest.approx(0.625, abs=0.02)


def save_run(folder, settings, wrong, accuracy):
    """Save a run whose test has two cars, and the given number of images predicted as the opposite class."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(settings))
    (folder / "epochs.csv").write_text(f"epoch,val_accuracy,val_loss\n1,0.5,1\n2,{accuracy},1\n")
    (folder / "best.pt").touch()
    rows = [{"relative_path": "", "model_name": f"{car}{settings['fold']}", "yaw_deg": yaw}
            for car in "ab" for yaw in YAWS]
    classes = [NAMES.index(yaw_to_label(row["yaw_deg"])) for row in rows]
    predicted = [(true + 2) % 4 if index < wrong else true for index, true in enumerate(classes)]
    for test_set in ("clean", "full"):
        path = result_path(folder, test_set, "best")
        write_predictions(path.with_suffix(".csv"), rows, settings, classes, np.eye(4)[predicted])
        metrics = calculate_metrics([row["yaw_deg"] for row in rows], classes, predicted, NAMES)
        path.write_text(json.dumps(metrics))


def test_tables(tmp_path, monkeypatch):
    experiments_file = tmp_path / "experiments.json"
    experiments_file.write_text(json.dumps(BLOCKS))
    monkeypatch.setattr(experiments, "EXPERIMENTS_FILE", experiments_file)
    wrong = {("full", 0): 0, ("full", 1): 4, ("light", 0): 8, ("light", 1): 8}
    for (set_name, fold), count in wrong.items():
        for rate, accuracy in ((0.0001, 0.8), (0.0003, 0.9)):
            if rate == 0.0003 or (set_name, fold) == ("full", 0):
                settings = {"set": set_name, "classes": 4, "fold": fold, "network": "resnet18",
                            "learning_rate": rate, "epochs": 32}
                folder = experiments.run_folder(settings, tmp_path / "runs")
                save_run(folder, settings | {"class_names": NAMES, "seed": 42}, count, accuracy)
    monkeypatch.setattr("sys.argv", ["program", "--runs-dir", str(tmp_path / "runs"), "--output-dir", str(tmp_path / "out")])
    summarize.main()

    def table(name, **wanted):
        with (tmp_path / f"out/{name}.csv").open() as csv_file:
            return [row for row in csv.DictReader(csv_file) if all(row[key] == value for key, value in wanted.items())]

    assert [row["chosen"] for row in table("learning_rates")] == ["0", "1"]
    assert len(table("runs")) == 8  # the learning rate that was not chosen is left out
    row, = table("summary", train_set="full", test_set="clean")
    assert (row["repetitions"], row["images"], row["cars"]) == ("2", "32", "4")
    assert float(row["accuracy_mean"]) == pytest.approx(0.875)  # 100% and 75%
    assert float(row["accuracy_sd"]) == pytest.approx(0.176777, abs=1e-5)
    assert float(row["opposite_share_mean"]) == pytest.approx(0.125) and float(row["neighbour_share_mean"]) == 0
    cars = {row["car"]: float(row["accuracy"]) for row in table("cars", train_set="full", test_set="clean")}
    assert cars == {"a0": 1, "b0": 1, "a1": 0.5, "b1": 1}
    confusion = table("confusion", train_set="full", test_set="clean")
    assert sum(int(row["images"]) for row in confusion) == 32
    assert sum(int(row["images"]) for row in confusion if row["true_class"] != row["predicted_class"]) == 4
    boundary = table("boundary", train_set="light", test_set="full")
    assert sum(int(row["images"]) for row in boundary) == 32 and sum(int(row["wrong"]) for row in boundary) == 16
    assert boundary[0]["to_deg"] == "5" and boundary[0]["images"] == "8"  # 44 and 314 degrees, 4 cars
    difference, = table("differences", test_set="clean")
    assert (difference["changed"], difference["first"], difference["second"]) == ("train_set", "full", "light")
    assert float(difference["second_minus_first"]) == pytest.approx(0.5 - 0.875)
