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


def read_folds():
    with FOLDS_FILE.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def cars_of_part(fold, part):
    """Return the names of the cars in one part of a fold."""
    return [row["model_name"] for row in read_folds() if row[f"fold_{fold}"] == part]


def some_cars(cars, count, fold):
    """Return a random part of the cars; a smaller selection is always inside the larger one."""
    if count > len(cars):
        raise ValueError(f"Fold {fold} has only {len(cars)} training cars")
    cars = sorted(cars)
    random.Random(f"{fold}/cars").shuffle(cars)
    return cars[:count]


def image_part(car, image_index, seed):
    """Split the 64 images of a car as 45 / 6 / 13, the ratio of the folds.

    Wrong on purpose: every car is in all parts. It shows how much too good such a result is.
    """
    order = list(range(64))
    random.Random(f"{seed}/{car}").shuffle(order)
    return "train" if order[image_index] < 45 else "val" if order[image_index] < 51 else "test"


class OrientationDataset(Dataset):
    def __init__(self, set_name, cars, part, class_count, data_dir=DATA_DIR, image_split_seed=None):
        config = load_set_config(set_name)
        self.dataset_dir = data_dir / "datasets" / config.get("images_from", set_name)
        self.load_modules = config["load_modules"]
        self.photos = list_photos(data_dir / "backgrounds", part) if "background" in self.load_modules else []
        self.seed = json.loads((self.dataset_dir / "config.json").read_text(encoding="utf-8"))["seed"]

        self.rows = [row for row in read_metadata(self.dataset_dir / "metadata.csv") if row["model_name"] in cars]
        missing = set(cars) - {row["model_name"] for row in self.rows}
        if missing or not cars:
            raise ValueError(f"{self.dataset_dir}: no images of {sorted(missing) or 'any car'}")
        if image_split_seed is not None:
            self.rows = [
                row for row in self.rows
                if image_part(row["model_name"], int(row["image_index"]), image_split_seed) == part
            ]
        self.classes = [CLASS_NAMES[class_count].index(row[f"label_{class_count}"]) for row in self.rows]

    def keep_images(self, count, fold):
        """Keep only `count` images, as evenly from every car as possible; a smaller part is inside the larger one."""
        if count > len(self.rows):
            raise ValueError(f"There are only {len(self.rows)} images")
        ranks = {car: list(range(64)) for car in sorted({row["model_name"] for row in self.rows})}
        cars = list(ranks)
        random.Random(f"{fold}/images").shuffle(cars)
        for car, order in ranks.items():
            random.Random(f"{fold}/{car}/images").shuffle(order)
        order = sorted(range(len(self.rows)), key=lambda index: (
            ranks[self.rows[index]["model_name"]][int(self.rows[index]["image_index"])],
            cars.index(self.rows[index]["model_name"]),
        ))
        kept = sorted(order[:count])
        self.rows, self.classes = [self.rows[index] for index in kept], [self.classes[index] for index in kept]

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
