"""The list of all trainings, from configs/experiments.json.

A block contains every combination of its settings. Blocks without a learning rate use the one that
was the best for the network in the "learning rates" block, on the validation cars of fold 0. A block can
have its own number of epochs.
"""

import csv
import itertools
import json

from src.generation.config import PROJECT_ROOT
from src.training.train import parse_args, run_name

EXPERIMENTS_FILE = PROJECT_ROOT / "configs/experiments.json"


def best_validation(run_dir):
    """Return the accuracy and the negative loss of the best epoch; the larger pair is better."""
    with (run_dir / "epochs.csv").open("r", newline="", encoding="utf-8") as csv_file:
        return max((float(row["val_accuracy"]), -float(row["val_loss"])) for row in csv.DictReader(csv_file))


def training_arguments(settings):
    """Return the settings as command line arguments of train.py."""
    arguments = []
    for name, value in settings.items():
        arguments += [f"--{name.replace('_', '-')}"] + ([] if value is True else [str(value)])
    return arguments


def run_folder(settings, runs_dir):
    return runs_dir / run_name(parse_args(training_arguments(settings)))


def best_learning_rate(network, rate_runs, runs_dir):
    """Return None until the network is trained with every learning rate."""
    folders = {run["learning_rate"]: run_folder(run, runs_dir) for run in rate_runs if run["network"] == network}
    if not folders or not all(folder.exists() for folder in folders.values()):
        return None
    return max(folders, key=lambda rate: best_validation(folders[rate]))


def read_blocks(epochs, runs_dir):
    """Return the name and the runs of every block; a run that has no learning rate yet is None."""
    blocks, rate_runs = {}, []
    for block in json.loads(EXPERIMENTS_FILE.read_text(encoding="utf-8")):
        name = block.pop("name")
        runs = [dict(zip(block, values)) for values in itertools.product(*block.values())]
        runs = [run | {"epochs": run.get("epochs", epochs)} for run in runs]
        if "learning_rate" in block:
            rate_runs = runs
        else:
            rates = {network: best_learning_rate(network, rate_runs, runs_dir) for network in block["network"]}
            runs = [run | {"learning_rate": rates[run["network"]]} if rates[run["network"]] else None for run in runs]
        blocks[name] = runs
    return blocks
