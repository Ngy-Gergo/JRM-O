"""Save a contact sheet of the images that a network sees in one set."""

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.config import load_set_config  # noqa: E402
from src.generation.metadata_writer import read_metadata  # noqa: E402
from src.training.background import list_photos  # noqa: E402
from src.training.crop import INPUT_SIZE  # noqa: E402
from src.training.load_image import load_image  # noqa: E402

COLUMNS, ROWS = 8, 4


def main():
    default_dir = Path(json.loads((PROJECT_ROOT / "configs/paths.json").read_text(encoding="utf-8"))["data_dir"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True, help="Name of a file in configs/sets")
    parser.add_argument("--output", type=Path, required=True, help="PNG file to write")
    parser.add_argument("--data-dir", type=Path, default=default_dir)
    parser.add_argument("--epoch", type=int, default=1)
    args = parser.parse_args()

    config = load_set_config(args.set)
    dataset_dir = args.data_dir / "datasets" / config.get("images_from", args.set)
    seed = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))["seed"]
    photos = list_photos(args.data_dir / "backgrounds", "train") if "background" in config["load_modules"] else []

    rows = read_metadata(dataset_dir / "metadata.csv")
    rows = random.Random(seed).sample(rows, min(COLUMNS * ROWS, len(rows)))
    sheet = Image.new("RGB", (COLUMNS * INPUT_SIZE, ROWS * INPUT_SIZE), "white")
    for number, row in enumerate(rows):
        image = load_image(dataset_dir, row, config["load_modules"], photos, seed, args.epoch)
        sheet.paste(image, (number % COLUMNS * INPUT_SIZE, number // COLUMNS * INPUT_SIZE))
    sheet.save(args.output)
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
