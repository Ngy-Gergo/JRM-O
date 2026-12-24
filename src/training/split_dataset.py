"""Split the cars into 5 folds, so that no car is ever in two parts of the same fold.

Every car is in the test part of exactly one fold. The types (sedan, suv, ...) come from
configs/vehicle_models.csv and are spread evenly over the folds.
"""

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.model_files import find_models  # noqa: E402

FOLD_COUNT = 5
VEHICLE_TYPES = ("compact", "estate", "suv", "van", "sedan", "sports", "classic", "pickup")


def read_vehicle_types(path):
    """Return the type of every car in the vehicle table."""
    # The table is edited in Excel, which may save the author names in another encoding.
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as csv_file:
        rows = list(csv.DictReader(csv_file, delimiter=";"))
    types = {row["model_name"]: row["type"] for row in rows}
    if len(types) != len(rows):
        raise ValueError(f"{path}: a car is listed twice")
    wrong = [name for name, vehicle_type in types.items() if vehicle_type not in VEHICLE_TYPES]
    if wrong:
        raise ValueError(f"{path}: wrong type for {', '.join(wrong)}. Allowed: {', '.join(VEHICLE_TYPES)}")
    return types


def make_folds(types, seed):
    """Return the part (train, val or test) of every car in each fold."""
    cars = sorted(types)
    random.Random(seed).shuffle(cars)
    cars.sort(key=types.get)  # keeps the random order inside a type
    groups = [cars[number::FOLD_COUNT] for number in range(FOLD_COUNT)]

    folds = []
    for number, test_cars in enumerate(groups):
        # Every second car of the next group: about 10% of all cars, with mixed types.
        val_cars = groups[(number + 1) % FOLD_COUNT][1::2]
        folds.append({
            car: "test" if car in test_cars else "val" if car in val_cars else "train"
            for car in sorted(types)
        })
    return folds


def write_folds(path, types, folds):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["model_name", "type", *(f"fold_{number}" for number in range(FOLD_COUNT))])
        for car in sorted(types):
            writer.writerow([car, types[car], *(fold[car] for fold in folds)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "assets/models_normalized")
    parser.add_argument("--vehicle-table", type=Path, default=PROJECT_ROOT / "configs/vehicle_models.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "configs/folds.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Trained networks belong to the old folds")
    args = parser.parse_args()

    types = read_vehicle_types(args.vehicle_table)
    different = set(types) ^ {path.stem for path in find_models(args.models_dir)}
    if different:
        sys.exit(f"[Error] Only in the vehicle table or only in {args.models_dir}: {', '.join(sorted(different))}")
    if args.output.exists() and not args.overwrite:
        sys.exit(f"[Error] {args.output} already exists. New folds make the trained networks invalid.")

    folds = make_folds(types, args.seed)
    write_folds(args.output, types, folds)
    for number, fold in enumerate(folds):
        counts = Counter(fold.values())
        test_types = Counter(types[car] for car, part in fold.items() if part == "test")
        print(f"Fold {number}: {counts['train']} train, {counts['val']} val, {counts['test']} test {dict(test_types)}")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
