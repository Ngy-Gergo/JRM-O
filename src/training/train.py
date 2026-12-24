"""Train one neural network on one set and one fold.

The run gets its own folder. Until the training is finished the folder name ends in "_unfinished",
so an interrupted training is never mistaken for a finished one, and simply starts again.

The training stops early if the validation result has not improved for some epochs (patience).
The network of the best epoch is the main result; the last one is saved too. If the best epoch is
later than 32, the best of the first 32 is also kept: comparing the two on real photos shows whether
the longer training only helped on synthetic images.
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.config import SETS_DIR  # noqa: E402
from src.generation.label_utils import CLASS_NAMES  # noqa: E402
from src.training.dataset import DATA_DIR, OrientationDataset, cars_of_part, fixed_batches, train_batches  # noqa: E402
from src.training.network import NETWORK_WEIGHTS, create_network, predict  # noqa: E402

BATCH_SIZE = 16
WARMUP_EPOCHS = 2
EARLY_EPOCHS = 32
WEIGHT_DECAY = 0.01


def learning_rate_share(step, steps_per_epoch, epochs):
    """Rise evenly during the warm-up, then fall to zero along a cosine curve."""
    warmup, total = WARMUP_EPOCHS * steps_per_epoch, epochs * steps_per_epoch
    if step < warmup:
        return (step + 1) / warmup
    return (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1))) / 2


def train_epoch(network, batches, optimizer, scheduler, device):
    """Return the average loss and the accuracy on the training images."""
    network.train()
    loss_sum = correct = count = 0
    for images, classes in batches:
        images, classes = images.to(device), classes.to(device)
        outputs = network(images)
        loss = cross_entropy(outputs, classes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach() * len(classes)
        correct += (outputs.argmax(1) == classes).sum()
        count += len(classes)
    return float(loss_sum) / count, float(correct) / count


def run_name(args):
    return (
        f"{args.set}_{args.classes}classes_{args.network}_fold{args.fold}"
        f"_lr{args.learning_rate:g}_{args.epochs}epochs_patience{args.patience}_seed{args.seed}"
    )


def save_network(path, network, epoch):
    """Save in one step, so an existing file is always complete."""
    temporary = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "network": network.state_dict()}, temporary)
    temporary.replace(path)


def train(args, run_dir):
    """Train the network; write the settings, the results of every epoch and the last and best network."""
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cars = {part: cars_of_part(args.fold, part) for part in ("train", "val", "test")}
    settings = {
        "set": args.set, "fold": args.fold, "network": args.network, "weights": NETWORK_WEIGHTS[args.network],
        "class_names": CLASS_NAMES[args.classes], "learning_rate": args.learning_rate, "max_epochs": args.epochs,
        "patience": args.patience, "batch_size": BATCH_SIZE, "warmup_epochs": WARMUP_EPOCHS,
        "weight_decay": WEIGHT_DECAY, "seed": args.seed, "torch": torch.__version__, "cars": cars,
    }
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    batches = train_batches(
        OrientationDataset(args.set, cars["train"], "train", args.classes, args.data_dir),
        BATCH_SIZE, args.seed, args.workers,
    )
    val_batches = fixed_batches(
        OrientationDataset(args.set, cars["val"], "val", args.classes, args.data_dir), BATCH_SIZE
    )
    network = create_network(args.network, args.classes).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), args.learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_share(step, len(batches), args.epochs)
    )

    best, best_epoch = None, 0
    with (run_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            batches.sampler.epoch = epoch
            train_loss, train_accuracy = train_epoch(network, batches, optimizer, scheduler, device)
            outputs, classes = predict(network, val_batches, device)
            val_loss = float(cross_entropy(outputs, classes))
            val_accuracy = float((outputs.argmax(1) == classes).float().mean())
            if not math.isfinite(train_loss + val_loss):
                raise RuntimeError(f"The loss is not a number in epoch {epoch}")

            seconds = time.perf_counter() - start
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy, round(seconds, 1)])
            csv_file.flush()
            print(
                f"Epoch {epoch}/{args.epochs}: train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
                f"val loss {val_loss:.4f}, accuracy {val_accuracy:.4f} | {seconds:.0f} s", flush=True,
            )
            # The validation part is small, so equal accuracies are common; then the loss decides.
            if best is None or (val_accuracy, -val_loss) > best:
                if best_epoch <= EARLY_EPOCHS < epoch:
                    shutil.copy(run_dir / "best.pt", run_dir / f"best_{EARLY_EPOCHS}.pt")
                best, best_epoch = (val_accuracy, -val_loss), epoch
                save_network(run_dir / "best.pt", network, epoch)
            if epoch - best_epoch >= args.patience:
                print(f"[Stop] No improvement since epoch {best_epoch}")
                break
    save_network(run_dir / "last.pt", network, epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True, choices=sorted(path.stem for path in SETS_DIR.glob("*.json")))
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--network", required=True, choices=NETWORK_WEIGHTS)
    parser.add_argument("--classes", required=True, type=int, choices=CLASS_NAMES)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--epochs", type=int, default=32, help="Largest number of epochs")
    parser.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without improvement")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8, help="Processes that load the training images")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "training_runs", help="Folder of all runs")
    args = parser.parse_args()

    run_dir = args.output_dir / run_name(args)
    if run_dir.exists():
        sys.exit(f"[Error] {run_dir} already exists. Finished runs are never overwritten.")
    unfinished_dir = run_dir.with_name(run_dir.name + "_unfinished")
    # last.pt is written at the very end. If it exists, only the renaming failed, for example because
    # a file of the folder was open in another program.
    if not (unfinished_dir / "last.pt").exists():
        if unfinished_dir.exists():
            shutil.rmtree(unfinished_dir)  # left by an interrupted training
        unfinished_dir.mkdir(parents=True)
        train(args, unfinished_dir)
    unfinished_dir.rename(run_dir)
    print(f"[Done] {run_dir}")


if __name__ == "__main__":
    main()
