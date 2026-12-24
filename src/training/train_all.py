"""Train every network of configs/experiments.json; finished runs are skipped."""

import csv
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from src.generation.config import PROJECT_ROOT
from src.training.experiments import best_validation, read_blocks, run_folder, training_arguments


def train_one(settings, runs_dir, data_dir, workers, pause_file):
    """Run train.py, unless the run is finished or a pause was asked for. Return False if it failed twice."""
    folder = run_folder(settings, runs_dir)
    if folder.exists() or pause_file.exists():
        return True
    log_path = runs_dir / "logs" / f"{folder.name}.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "src/training/train.py", *training_arguments(settings), "--workers", str(workers),
        "--data-dir", str(data_dir), "--output-dir", str(runs_dir),
    ]
    for _ in range(2):  # an error can be temporary, such as too little free memory
        print(f"[Start] {folder.name}", flush=True)
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"[Error] {folder.name}: {error}, see {log_path}", flush=True)
        else:
            print(f"[Done]  {folder.name}: validation accuracy {best_validation(folder)[0]:.4f}", flush=True)
            return True
    return False


def train_all(epochs, parallel, workers, data_dir, runs_dir, pause_file):
    """Train the blocks one after the other; return the number of failed runs.

    A run also fails if its network has no learning rate, because a run of the first block failed.
    """
    failed = 0
    for name in read_blocks(epochs, runs_dir):
        # Read again: the learning rates are only known after the first block.
        runs = read_blocks(epochs, runs_dir)[name]
        print(f"[Block] {name}: {len(runs)} runs", flush=True)
        with ThreadPoolExecutor(parallel) as pool:
            results = list(pool.map(
                lambda run: run is not None and train_one(run, runs_dir, data_dir, workers, pause_file), runs
            ))
        failed += results.count(False)
        if pause_file.exists():
            break
    return failed


def print_training_status(epochs, parallel, runs_dir):
    """Print the finished runs of each block and estimate the remaining time."""
    seconds, remaining, unknown = {}, set(), 0
    for name, runs in read_blocks(epochs, runs_dir).items():
        folders = [run_folder(run, runs_dir) if run else None for run in runs]
        finished = [folder for folder in folders if folder and folder.exists()]
        print(f"{name:<22} {len(finished)}/{len(runs)} runs")
        for folder in finished:
            with (folder / "epochs.csv").open("r", newline="", encoding="utf-8") as csv_file:
                seconds[folder] = sum(float(row["seconds"]) for row in csv.DictReader(csv_file))
        remaining |= set(folders) - {None, *finished}
        unknown += folders.count(None)  # the learning rate is not chosen yet
    if remaining and seconds:
        hours = (len(remaining) + unknown) * statistics.mean(seconds.values()) / parallel / 3600
        print(f"About {hours:.1f} hours left")
