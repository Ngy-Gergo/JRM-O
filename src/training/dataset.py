"""The images of one part (train, val or test) of a fold, as the networks get them."""

import csv
import json
import random
from pathlib import Path

from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms.functional import normalize, to_tensor

from src.generation.config import PROJECT_ROOT, load_set_config
from src.generation.label_utils import CLASS_NAMES
from src.generation.metadata_writer import read_metadata
from src.training.background import list_photos
from src.training.load_image import load_image

DATA_DIR = Path(json.loads((PROJECT_ROOT / "configs/paths.json").read_text(encoding="utf-8"))["data_dir"])
FOLDS_FILE = PROJECT_ROOT / "configs/folds.csv"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def cars_of_part(fold, part):
    """Return the names of the cars in one part of a fold."""
    with FOLDS_FILE.open("r", newline="", encoding="utf-8") as csv_file:
        return [row["model_name"] for row in csv.DictReader(csv_file) if row[f"fold_{fold}"] == part]


class OrientationDataset(Dataset):
    def __init__(self, set_name, cars, part, class_count, data_dir=DATA_DIR):
        config = load_set_config(set_name)
        self.dataset_dir = data_dir / "datasets" / config.get("images_from", set_name)
        self.load_modules = config["load_modules"]
        self.photos = list_photos(data_dir / "backgrounds", part) if "background" in self.load_modules else []
        self.seed = json.loads((self.dataset_dir / "config.json").read_text(encoding="utf-8"))["seed"]

        self.rows = [row for row in read_metadata(self.dataset_dir / "metadata.csv") if row["model_name"] in cars]
        missing = set(cars) - {row["model_name"] for row in self.rows}
        if missing or not cars:
            raise ValueError(f"{self.dataset_dir}: no images of {sorted(missing) or 'any car'}")
        self.classes = [CLASS_NAMES[class_count].index(row[f"label_{class_count}"]) for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        """The item is an image index, or an (image index, epoch) pair in training."""
        index, epoch = item if isinstance(item, tuple) else (item, None)
        image = load_image(self.dataset_dir, self.rows[index], self.load_modules, self.photos, self.seed, epoch)
        return normalize(to_tensor(image), IMAGENET_MEAN, IMAGENET_STD), self.classes[index]


class ShuffledEpoch(Sampler):
    """A new random order in every epoch. The epoch goes with every index, so all loader processes know it."""

    def __init__(self, image_count, seed):
        self.image_count, self.seed, self.epoch = image_count, seed, 1

    def __len__(self):
        return self.image_count

    def __iter__(self):
        order = list(range(self.image_count))
        random.Random(f"{self.seed}/{self.epoch}").shuffle(order)
        return iter([(index, self.epoch) for index in order])


def train_batches(dataset, batch_size, seed, workers):
    """Set `sampler.epoch` before every epoch."""
    sampler = ShuffledEpoch(len(dataset), seed)
    return DataLoader(
        dataset, batch_size, sampler=sampler, num_workers=workers, persistent_workers=workers > 0,
        pin_memory=True, drop_last=True,  # batch normalization fails on a last batch of one image
    )


def fixed_batches(dataset, batch_size):
    """Return all images in their original order; they never change, so they are loaded only once.

    Starting loader processes would take longer than loading these few images here.
    """
    return list(DataLoader(dataset, batch_size))
