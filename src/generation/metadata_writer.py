"""Write metadata CSV files: one per car while rendering, one for the finished set."""

import csv

METADATA_COLUMNS = (
    "relative_path", "model_name", "image_index", "yaw_deg", "label_4", "label_8", "label_16",
    "box_left", "box_top", "box_right", "box_bottom",
    "camera_distance_m", "camera_height_m", "camera_lens_mm",
    "light_azimuth_deg", "light_elevation_deg", "light_strength", "light_warmth",
)


def car_metadata_path(model_path, dataset_dir):
    return dataset_dir / "metadata" / f"{model_path.stem}.csv"


def is_finished(model_path, dataset_dir):
    """A car is finished if its metadata exists and is newer than its model file."""
    path = car_metadata_path(model_path, dataset_dir)
    return path.exists() and path.stat().st_mtime > model_path.stat().st_mtime


def write_metadata(path, rows):
    """Write the rows in one step, so an existing file is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_metadata(path):
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))
