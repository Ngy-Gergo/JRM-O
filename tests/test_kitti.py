"""Tests of the KITTI crops and of the training on them."""

import csv
import io
import json
import math
import zipfile

import pytest
import torch
from PIL import Image

from src.dataset_tools import kitti_crops
from src.dataset_tools.kitti_crops import alpha_to_yaw, difficulty, make_crops, read_cars, val_recordings
from src.generation.label_utils import yaw_to_label
from src.training import train_kitti
from src.training.network import create_network


@pytest.mark.parametrize("alpha_deg, yaw, label", [
    (-90, 0, "leaving"), (90, 180, "approaching"), (180, 90, "moving_left"), (-180, 90, "moving_left"),
    (0, 270, "moving_right"),
])
def test_angle_of_kitti(alpha_deg, yaw, label):
    assert alpha_to_yaw(math.radians(alpha_deg)) == pytest.approx(yaw)
    assert yaw_to_label(alpha_to_yaw(math.radians(alpha_deg))) == label


@pytest.mark.parametrize("height, occluded, truncated, expected", [
    (40, 0, 0.15, "easy"), (39.9, 0, 0, "moderate"), (100, 1, 0, "moderate"), (100, 0, 0.16, "moderate"),
    (25, 1, 0.30, "moderate"), (24.9, 0, 0, None), (100, 2, 0, None), (100, 3, 0, None), (100, 0, 0.31, None),
])
def test_difficulty(height, occluded, truncated, expected):
    assert difficulty(height, occluded, truncated) == expected


def label_line(name="Car", alpha=-1.5708, box="10 10 60 60"):
    return f"{name} 0.00 0 {alpha} {box} 1.5 1.6 4.0 1 2 20 -1.5"


def test_only_cars_are_read():
    text = "\n".join([label_line("Van"), label_line(), label_line("DontCare"), label_line(box="10 10 60 20")])
    cars = read_cars(text)
    assert [(car["number"], car["level"], car["label_4"], car["box_right"]) for car in cars] == [
        (1, "easy", "leaving", 60.0)
    ]


def test_whole_recordings_are_held_out():
    recordings = {f"{image:06d}": f"drive_{image // 5}" for image in range(500)}
    recordings |= {f"{image:06d}": "long_drive" for image in range(500, 600)}
    chosen = val_recordings(recordings)
    held_out = sum(recording in chosen for recording in recordings.values())
    assert 90 <= held_out < 95 and "long_drive" not in chosen and chosen == val_recordings(recordings)


@pytest.fixture
def crops_dir(tmp_path, monkeypatch):
    """A small KITTI: every image has four cars, one of each class; image 9 belongs to the test half."""
    monkeypatch.setattr(kitti_crops, "LARGEST_VAL_RECORDING", 0.5)
    (tmp_path / "chen_split").mkdir()
    (tmp_path / "chen_split/train.txt").write_text("\n".join(f"{image:06d}" for image in range(9)))
    with zipfile.ZipFile(tmp_path / "devkit_object.zip", "w") as devkit:
        devkit.writestr("mapping/train_mapping.txt", "\n".join(f"day drive_{line // 2} {line}" for line in range(10)))
        devkit.writestr("mapping/train_rand.txt", ",".join(str(line) for line in range(10, 0, -1)))
    photo = io.BytesIO()
    Image.new("RGB", (100, 80), "red").save(photo, "PNG")
    with (zipfile.ZipFile(tmp_path / "data_object_label_2.zip", "w") as labels,
          zipfile.ZipFile(tmp_path / "data_object_image_2.zip", "w") as photos):
        for image in range(9):  # reading the test image would fail
            labels.writestr(f"training/label_2/{image:06d}.txt",
                            "\n".join(label_line(alpha=alpha) for alpha in (-1.57, 3.14, 1.57, 0)))
            photos.writestr(f"training/image_2/{image:06d}.png", photo.getvalue())
    make_crops(tmp_path, tmp_path / "crops")
    return tmp_path / "crops"


def test_crops_and_their_list(crops_dir):
    with (crops_dir / "cars.csv").open() as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 36 and all(Image.open(crops_dir / row["relative_path"]).size == (224, 224) for row in rows)
    # Image 0 is line 10 of the mapping.
    assert (rows[0]["relative_path"], rows[0]["recording"]) == ("000000_00.png", "drive_4")
    parts = {part: {row["recording"] for row in rows if row["part"] == part} for part in ("train", "val")}
    assert parts["train"] and parts["val"] and not parts["train"] & parts["val"]


def test_rare_classes_get_larger_weights():
    weights = train_kitti.class_weights([0] * 6 + [1] * 2 + [2] * 3 + [3])
    assert weights.tolist() == pytest.approx([0.5, 1.5, 1, 3])


def test_training_on_the_crops(crops_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(train_kitti, "BATCH_SIZE", 4)
    monkeypatch.setattr(train_kitti, "create_network", lambda name, count: create_network(name, count, pretrained=False))
    arguments = ["program", "--network", "resnet18", "--learning-rate", "0.001", "--epochs", "2", "--workers", "0",
                 "--crops-dir", str(crops_dir), "--output-dir", str(tmp_path / "runs")]
    monkeypatch.setattr("sys.argv", arguments)
    train_kitti.main()
    run_dir = tmp_path / "runs/kitti_4classes_resnet18_lr0.001_2epochs_seed1"
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["train_images"] + settings["val_images"] == 36 and settings["class_weights"] == [1, 1, 1, 1]
    metrics = json.loads((run_dir / "val_best.json").read_text())
    assert metrics["balanced_accuracy"] == pytest.approx(train_kitti.best_result(run_dir)[0])
    assert torch.load(run_dir / "last.pt")["epoch"] == 2 and (run_dir / "best.pt").exists()
    with pytest.raises(SystemExit):
        train_kitti.main()


def test_every_seed_uses_the_best_learning_rate(tmp_path, monkeypatch):
    started = []

    def fake_training(command, **options):
        settings = dict(zip(command[2::2], command[3::2]))
        rate, network = float(settings["--learning-rate"]), settings["--network"]
        started.append((network, rate, int(settings["--seed"])))
        folder = tmp_path / train_kitti.run_name(network, rate, settings["--seed"], 32)
        folder.mkdir()
        accuracy = 0.9 if rate == (1e-4 if network == "resnet18" else 1e-3) else 0.8
        (folder / "epochs.csv").write_text(f"val_balanced_accuracy,val_loss\n{accuracy},1\n0.7,0.1\n")

    monkeypatch.setattr(train_kitti.subprocess, "run", fake_training)
    monkeypatch.setattr("sys.argv", ["program", "--output-dir", str(tmp_path)])
    train_kitti.main()
    assert len(started) == 16 and len(set(started)) == 16
    assert {run for run in started if run[2] > 1} == {
        (network, rate, seed) for network, rate in (("resnet18", 1e-4), ("resnet50", 1e-3)) for seed in (2, 3, 4, 5)
    }
    train_kitti.main()
    assert len(started) == 16
