"""Download outdoor panoramas and cut background photos from them.

The panoramas are CC0 images of polyhaven.com, listed in configs/backgrounds.json. Every
panorama belongs to only one part (train, val or test), so test backgrounds are never seen
in training. Changing the list moves panoramas to other parts, so do not change it after the
first training. Downloaded panoramas are kept, so an interrupted run can be started again.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs/backgrounds.json"
PATHS_CONFIG = PROJECT_ROOT / "configs/paths.json"

API_URL = "https://api.polyhaven.com/files/"
HEADERS = {"User-Agent": "vehicle-orientation-backgrounds/1.0"}
PHOTO_SIZE = 384
VIEW_SIZE = 3 * PHOTO_SIZE  # cut larger, then shrink, so the photos have no jagged edges
VIEW_ANGLE_RANGE_DEG = (20, 50)
PITCH_RANGE_DEG = (-6, 2)  # the horizon stays near the middle, as in the car images
VAL_SHARE, TEST_SHARE = 0.1, 0.2

Image.MAX_IMAGE_PIXELS = None  # the panoramas are larger than the safety limit of Pillow


def read_url(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as response:
        return response.read()


def download_panorama(name, path):
    """Download the JPG version of a panorama and check that it arrived unchanged."""
    info = json.loads(read_url(API_URL + name))["tonemapped"]
    content = read_url(info["url"])
    if hashlib.md5(content).hexdigest() != info["md5"]:
        raise OSError(f"{name}: the downloaded file is damaged, start the script again")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def split_panoramas(names, seed):
    """Return the part of every panorama."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    test_count, val_count = round(len(names) * TEST_SHARE), round(len(names) * VAL_SHARE)
    parts = ["test"] * test_count + ["val"] * val_count
    parts += ["train"] * (len(names) - len(parts))
    return dict(zip(names, parts))


def cut_view(panorama, yaw_deg, pitch_deg, view_angle_deg):
    """Return what a normal camera would see from the middle of the panorama."""
    height, width = panorama.shape[:2]
    half = math.tan(math.radians(view_angle_deg) / 2)
    steps = (np.arange(VIEW_SIZE) + 0.5) / VIEW_SIZE * 2 - 1
    x, y = np.meshgrid(steps * half, -steps * half)

    # Rays of the camera (x right, y up, looking along z), tilted by the pitch.
    pitch = math.radians(pitch_deg)
    up = y * math.cos(pitch) + math.sin(pitch)
    forward = math.cos(pitch) - y * math.sin(pitch)
    longitude = np.arctan2(x, forward) + math.radians(yaw_deg)
    latitude = np.arctan2(up, np.hypot(x, forward))

    columns = (longitude / (2 * math.pi) + 0.5) * width
    rows = (0.5 - latitude / math.pi) * height
    return panorama[np.clip(rows.astype(int), 0, height - 1), np.floor(columns).astype(int) % width]


def cut_photos(name, panorama_path, output_dir, count, seed):
    """Cut the photos of one panorama in evenly spread directions."""
    rng = random.Random(f"{seed}/{name}")
    with Image.open(panorama_path) as image:
        panorama = np.asarray(image.convert("RGB"))
    for index in range(count):
        yaw = (index + rng.random()) * 360 / count
        view = cut_view(panorama, yaw, rng.uniform(*PITCH_RANGE_DEG), rng.uniform(*VIEW_ANGLE_RANGE_DEG))
        photo = Image.fromarray(view).resize((PHOTO_SIZE, PHOTO_SIZE), Image.BOX)
        photo.save(output_dir / f"{name}_{index:02d}.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(json.loads(PATHS_CONFIG.read_text(encoding="utf-8"))["data_dir"])
    parser.add_argument("--data-dir", type=Path, default=default_dir)
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    names, count = config["panoramas"], config["crops_per_panorama"]
    panoramas_dir, photos_dir = args.data_dir / "panoramas", args.data_dir / "backgrounds"
    panoramas_dir.mkdir(parents=True, exist_ok=True)
    if photos_dir.exists():
        sys.exit(f"[Error] {photos_dir} already exists. Delete it to cut the photos again.")

    for number, name in enumerate(names, start=1):
        path = panoramas_dir / f"{name}.jpg"
        if not path.exists():
            print(f"[Download] {name} ({number}/{len(names)})", flush=True)
            download_panorama(name, path)

    # Cut into a temporary folder first, so an interrupted run never looks finished.
    temporary_dir = args.data_dir / "backgrounds_unfinished"
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)  # left by an interrupted run, maybe with another panorama list
    parts = split_panoramas(names, config["seed"])
    for number, (name, part) in enumerate(sorted(parts.items()), start=1):
        print(f"[Cut] {name} ({number}/{len(names)})", flush=True)
        output_dir = temporary_dir / part
        output_dir.mkdir(parents=True, exist_ok=True)
        cut_photos(name, panoramas_dir / f"{name}.jpg", output_dir, count, config["seed"])
    temporary_dir.replace(photos_dir)
    print(f"[Done] {len(names) * count} photos in {photos_dir}")


if __name__ == "__main__":
    main()
