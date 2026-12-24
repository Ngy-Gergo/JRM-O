"""Check a rendered dataset set: every image, angle, label and pixel box."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.label_utils import yaw_to_label  # noqa: E402
from src.generation.metadata_writer import METADATA_COLUMNS, read_metadata  # noqa: E402
from src.generation.sampling import image_yaw, images_per_model  # noqa: E402

BOX_TOLERANCE_PX = 4  # a hair-thin edge can be too transparent to count as visible
CAR_ALPHA = 128  # the ground shadow is always more transparent than this
MAX_PRINTED_ERRORS = 20


def check_angle(row, config):
    """The angle must be the one that belongs to this car and index, with matching labels."""
    yaw = float(row["yaw_deg"])
    if yaw != image_yaw(config, row["model_name"], int(row["image_index"])):
        yield "wrong yaw_deg"
    for count in (4, 8, 16):
        if row[f"label_{count}"] != yaw_to_label(yaw, count):
            yield f"label_{count} does not match yaw_deg"


def check_image(path, row, config):
    """The image must open, and the car must be where the metadata says."""
    if not path.is_file():
        yield "missing image"
        return
    try:
        with Image.open(path) as image:
            image.load()
    except OSError as error:
        yield f"unreadable image: {error}"
        return

    size = config["image_size"]
    if image.size != (size, size) or image.mode != "RGBA":
        yield f"wrong image format: {image.size} {image.mode}"
        return
    visible = image.getchannel("A").point(lambda alpha: 255 if alpha >= CAR_ALPHA else 0).getbbox()
    if visible is None:
        yield "empty image"
        return

    box = [float(row[f"box_{side}"]) for side in ("left", "top", "right", "bottom")]
    # How far the visible part reaches outside the box on each side; negative means it is smaller.
    outside = [box[0] - visible[0], box[1] - visible[1], visible[2] - box[2], visible[3] - box[3]]
    if min(box) < 0 or max(box) > size:
        yield "the car does not fit in the image"
    if min(outside) < -BOX_TOLERANCE_PX:
        yield "the car is smaller than its box"
    if max(outside) > BOX_TOLERANCE_PX:
        yield "the car is larger than its box"


def find_errors(dataset_dir):
    """Return the list of the problems found, and the metadata rows."""
    for name in ("config.json", "metadata.csv"):
        if not (dataset_dir / name).is_file():
            return [f"missing {name}"], []
    config = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    rows = read_metadata(dataset_dir / "metadata.csv")
    if not rows:
        return ["metadata.csv has no rows"], []
    if tuple(rows[0]) != METADATA_COLUMNS:
        return [f"wrong metadata columns: {', '.join(rows[0])}"], rows

    errors = []
    indexes, hashes = defaultdict(list), defaultdict(list)
    for row in rows:
        path = dataset_dir / row["relative_path"]
        indexes[row["model_name"]].append(int(row["image_index"]))
        for error in (*check_angle(row, config), *check_image(path, row, config)):
            errors.append(f"{row['relative_path']}: {error}")
        if path.is_file():
            hashes[hashlib.md5(path.read_bytes()).hexdigest()].append(row["relative_path"])

    for model_name, found in indexes.items():
        if sorted(found) != list(range(images_per_model(config))):
            errors.append(f"{model_name}: missing or repeated image_index")
    for count in (4, 8, 16):
        labels = Counter(row[f"label_{count}"] for row in rows)
        if len(labels) != count or len(set(labels.values())) != 1:
            errors.append(f"the {count} classes are not equally large")
    errors += [f"identical images: {', '.join(paths)}" for paths in hashes.values() if len(paths) > 1]

    listed = {row["relative_path"] for row in rows}
    on_disk = {path.relative_to(dataset_dir).as_posix() for path in dataset_dir.glob("images/*/*")}
    errors += [f"{path}: not in metadata.csv" for path in sorted(on_disk - listed)]
    return errors, rows


def inspect_dataset(dataset_dir):
    """Print a report and return the list of errors."""
    errors, rows = find_errors(Path(dataset_dir))
    print(f"[Inspect] {dataset_dir}: {len(rows)} images of {len({r['model_name'] for r in rows})} cars")
    for count in (4, 8, 16):
        labels = Counter(row.get(f"label_{count}") for row in rows)
        print(f"  {count} classes: {min(labels.values(), default=0)}-{max(labels.values(), default=0)} images per class")
    for error in errors[:MAX_PRINTED_ERRORS]:
        print(f"  [Error] {error}")
    if len(errors) > MAX_PRINTED_ERRORS:
        print(f"  ... and {len(errors) - MAX_PRINTED_ERRORS} more errors")
    print("  INVALID" if errors else "  VALID")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    return 1 if inspect_dataset(parser.parse_args().dataset_dir) else 0


if __name__ == "__main__":
    sys.exit(main())
