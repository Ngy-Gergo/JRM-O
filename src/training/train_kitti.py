"""Train ResNet18 and ResNet-50 on real photos: the training half of KITTI, cut out by kitti_crops.py.

The settings are those of train.py, with two differences, because KITTI shows mostly the back and the
front of the cars: the loss is weighted by class, and the best epoch is chosen by the balanced accuracy.
The learning rate is chosen on the held-out recordings with seed 1; seeds 2-5 use the best one.
Without --network all 16 trainings run, three at a time; finished ones are skipped.
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.nn.functional import cross_entropy
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, to_tensor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.label_utils import CLASS_NAMES  # noqa: E402
from src.training.dataset import DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, fixed_batches, train_batches  # noqa: E402
from src.training.metrics import calculate_metrics  # noqa: E402
from src.training.network import NETWORK_WEIGHTS, create_network, predict  # noqa: E402
from src.training.train import BATCH_SIZE, WARMUP_EPOCHS, WEIGHT_DECAY  # noqa: E402
from src.training.train import learning_rate_share, save_network, train_epoch  # noqa: E402

NAMES = list(CLASS_NAMES[4])
NETWORKS = ("resnet18", "resnet50")
LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
SEEDS = (1, 2, 3, 4, 5)


class KittiCars(Dataset):
    def __init__(self, crops_dir, part):
        with (crops_dir / "cars.csv").open("r", newline="", encoding="utf-8") as csv_file:
            self.rows = [row for row in csv.DictReader(csv_file) if row["part"] == part]
        self.crops_dir = crops_dir
        self.classes = [NAMES.index(row["label_4"]) for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        """The item is an image index, or an (image index, epoch) pair in training."""
        index = item[0] if isinstance(item, tuple) else item
        image = Image.open(self.crops_dir / self.rows[index]["relative_path"])
        return normalize(to_tensor(image), IMAGENET_MEAN, IMAGENET_STD), self.classes[index]


def class_weights(classes):
    """Return a weight for each class, so that every class counts the same in the loss."""
    counts = torch.bincount(torch.tensor(classes), minlength=len(NAMES))
    return len(classes) / (len(NAMES) * counts.float())


def run_name(network, learning_rate, seed, epochs):
    return f"kitti_4classes_{network}_lr{learning_rate:g}_{epochs}epochs_seed{seed}"


def train(args, run_dir):
    """Train one network; write the settings, every epoch, the best and the last network."""
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_images, val_images = (KittiCars(args.crops_dir, part) for part in ("train", "val"))
    weights = class_weights(train_images.classes)
    settings = {
        "set": "kitti", "network": args.network, "weights": NETWORK_WEIGHTS[args.network], "class_names": NAMES,
        "learning_rate": args.learning_rate, "epochs": args.epochs, "batch_size": BATCH_SIZE,
        "warmup_epochs": WARMUP_EPOCHS, "weight_decay": WEIGHT_DECAY, "seed": args.seed,
        "torch": torch.__version__, "class_weights": weights.tolist(),
        "train_images": len(train_images), "val_images": len(val_images),
    }
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    weights = weights.to(device)
    batches = train_batches(train_images, BATCH_SIZE, args.seed, args.workers)
    val_batches = fixed_batches(val_images, BATCH_SIZE)
    yaws = [float(row["yaw_deg"]) for row in val_images.rows]
    network = create_network(args.network, len(NAMES)).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), args.learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_share(step, len(batches), args.epochs)
    )

    best = None
    with (run_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                         "val_balanced_accuracy", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            batches.sampler.epoch = epoch
            train_loss, train_accuracy = train_epoch(network, batches, optimizer, scheduler, device, weights)
            outputs, classes = predict(network, val_batches, device)
            val_loss = float(cross_entropy(outputs, classes, weights.cpu()))
            metrics = calculate_metrics(yaws, classes.numpy(), outputs.argmax(1).numpy(), NAMES)
            if not math.isfinite(train_loss + val_loss):
                raise RuntimeError(f"The loss is not a number in epoch {epoch}")
            seconds = time.perf_counter() - start
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, metrics["accuracy"],
                             metrics["balanced_accuracy"], round(seconds, 1)])
            csv_file.flush()
            print(f"Epoch {epoch}/{args.epochs}: train loss {train_loss:.4f} | val loss {val_loss:.4f}, "
                  f"balanced accuracy {metrics['balanced_accuracy']:.4f} | {seconds:.0f} s", flush=True)
            if best is None or (metrics["balanced_accuracy"], -val_loss) > best:
                best = metrics["balanced_accuracy"], -val_loss
                save_network(run_dir / "best.pt", network, epoch)
                (run_dir / "val_best.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_network(run_dir / "last.pt", network, epoch)


def best_result(run_dir):
    """Return the balanced accuracy and the negative loss of the best epoch; the larger pair is better."""
    with (run_dir / "epochs.csv").open("r", newline="", encoding="utf-8") as csv_file:
        return max((float(row["val_balanced_accuracy"]), -float(row["val_loss"])) for row in csv.DictReader(csv_file))


def train_one(args, network, learning_rate, seed):
    """Start this program for one training, unless it is finished; its messages go into a file."""
    name = run_name(network, learning_rate, seed, args.epochs)
    if (args.output_dir / name).exists():
        return
    log_path = args.output_dir / "logs" / f"{name}.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Start] {name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run([
            sys.executable, __file__, "--network", network, "--learning-rate", str(learning_rate), "--seed", str(seed),
            "--epochs", str(args.epochs), "--workers", str(args.workers), "--crops-dir", str(args.crops_dir),
            "--output-dir", str(args.output_dir),
        ], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"[Done]  {name}: balanced accuracy {best_result(args.output_dir / name)[0]:.4f}", flush=True)


def train_all(args):
    """Try every learning rate with the first seed, then train the other seeds with the best one."""
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda run: train_one(args, *run),
                      [(network, rate, SEEDS[0]) for network in NETWORKS for rate in LEARNING_RATES]))
        chosen = {network: max(LEARNING_RATES, key=lambda rate: best_result(
            args.output_dir / run_name(network, rate, SEEDS[0], args.epochs))) for network in NETWORKS}
        print(f"[Learning rates] {chosen}", flush=True)
        list(pool.map(lambda run: train_one(args, *run),
                      [(network, chosen[network], seed) for network in NETWORKS for seed in SEEDS[1:]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=NETWORKS, help="Train only this one; needs a learning rate")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="Processes that load the training images")
    parser.add_argument("--crops-dir", type=Path, default=DATA_DIR / "kitti/train_crops")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "training_runs_kitti")
    args = parser.parse_args()
    if args.network is None:
        train_all(args)
        return
    if args.learning_rate is None:
        parser.error("--network needs --learning-rate")

    run_dir = args.output_dir / run_name(args.network, args.learning_rate, args.seed, args.epochs)
    if run_dir.exists():
        sys.exit(f"[Error] {run_dir} already exists. Finished runs are never overwritten.")
    unfinished_dir = run_dir.with_name(run_dir.name + "_unfinished")
    if unfinished_dir.exists():
        shutil.rmtree(unfinished_dir)  # left by an interrupted training
    unfinished_dir.mkdir(parents=True)
    train(args, unfinished_dir)
    unfinished_dir.rename(run_dir)
    print(f"[Done] {run_dir}")


if __name__ == "__main__":
    main()
