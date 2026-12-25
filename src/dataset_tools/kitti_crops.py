"""Cut the cars out of the training half of KITTI, for the networks trained on real photos.

Only the images of train.txt (the split of Chen et al.) are read; the other half is the final test.
About 15% of these images, whole recordings, are held out for validation. The photos stay in the zip files.
"""

import argparse
import csv
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.label_utils import CLASS_NAMES, yaw_to_label  # noqa: E402
from src.training.crop import crop_square  # noqa: E402

VAL_SHARE = 0.15
LARGEST_VAL_RECORDING = 0.06  # one long recording must not fill the validation part


def alpha_to_yaw(alpha):
    """Turn the observation angle of KITTI (radians) into our yaw: 0 = seen from behind, 90 = facing left."""
    return (270 - math.degrees(alpha)) % 360


def difficulty(height, occluded, truncated):
    """Return the official difficulty of KITTI, or None if the car is too small, occluded or cut off."""
    if height >= 40 and occluded == 0 and truncated <= 0.15:
        return "easy"
    if height >= 25 and occluded <= 1 and truncated <= 0.30:
        return "moderate"
    return None


def read_cars(label_text):
    """Return the easy and moderate cars of one label file."""
    cars = []
    for number, line in enumerate(label_text.splitlines()):
        name, truncated, occluded, alpha, *box = line.split()[:8]
        left, top, right, bottom = map(float, box)
        level = difficulty(bottom - top, int(occluded), float(truncated))
        if name == "Car" and level:
            yaw = alpha_to_yaw(float(alpha))
            cars.append({
                "number": number, "level": level, "yaw_deg": round(yaw, 3),
                **{f"label_{count}": yaw_to_label(yaw, count) for count in CLASS_NAMES},
                "box_left": left, "box_top": top, "box_right": right, "box_bottom": bottom,
            })
    return cars


def read_recordings(devkit):
    """Return the recording (drive) of every training image."""
    lines = [line.split() for line in devkit.read("mapping/train_mapping.txt").decode().splitlines() if line.strip()]
    order = [int(number) for number in devkit.read("mapping/train_rand.txt").decode().strip().split(",")]
    return {f"{image:06d}": lines[number - 1][1] for image, number in enumerate(order)}


def val_recordings(recording_of_image):
    """Choose random whole recordings until they have at least 15% of the images."""
    images, total = Counter(recording_of_image.values()), len(recording_of_image)
    recordings = sorted(images)
    random.Random("kitti-pilot").shuffle(recordings)
    chosen = []
    for recording in recordings:
        if sum(images[name] for name in chosen) >= VAL_SHARE * total:
            break
        if images[recording] <= LARGEST_VAL_RECORDING * total:
            chosen.append(recording)
    return chosen


def make_crops(kitti_dir, output_dir):
    """Write a 224 x 224 image of every car, and the list of them; return the rows of the list."""
    train_images = (kitti_dir / "chen_split/train.txt").read_text().split()
    with zipfile.ZipFile(kitti_dir / "devkit_object.zip") as devkit:
        recordings = read_recordings(devkit)
    recording_of_image = {image: recordings[image] for image in train_images}
    held_out = set(val_recordings(recording_of_image))

    output_dir.mkdir()
    rows = []
    with (zipfile.ZipFile(kitti_dir / "data_object_label_2.zip") as labels,
          zipfile.ZipFile(kitti_dir / "data_object_image_2.zip") as photos):
        for image, recording in recording_of_image.items():
            cars = read_cars(labels.read(f"training/label_2/{image}.txt").decode())
            if not cars:
                continue
            photo = Image.open(io.BytesIO(photos.read(f"training/image_2/{image}.png"))).convert("RGB")
            for car in cars:
                name = f"{image}_{car.pop('number'):02d}.png"
                box = [car[f"box_{side}"] for side in ("left", "top", "right", "bottom")]
                crop_square(photo, box).save(output_dir / name)
                part = "val" if recording in held_out else "train"
                rows.append({"relative_path": name, "recording": recording, "part": part, **car})
    with (output_dir / "cars.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    data_dir = Path(json.loads((PROJECT_ROOT / "configs/paths.json").read_text(encoding="utf-8"))["data_dir"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-dir", type=Path, default=data_dir / "kitti")
    parser.add_argument("--output-dir", type=Path, default=data_dir / "kitti/train_crops")
    args = parser.parse_args()
    if args.output_dir.exists():
        sys.exit(f"[Error] {args.output_dir} already exists.")

    rows = make_crops(args.kitti_dir, args.output_dir)
    for part in ("train", "val"):
        cars = [row for row in rows if row["part"] == part]
        print(f"{part}: {len(cars)} cars, {len({row['recording'] for row in cars})} recordings, "
              f"{dict(Counter(row['label_4'] for row in cars))}, {dict(Counter(row['level'] for row in cars))}")


if __name__ == "__main__":
    main()
