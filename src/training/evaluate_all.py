"""Test every finished network of configs/experiments.json on the clean and the full set."""

from src.training.evaluate import evaluate, result_path
from src.training.experiments import read_blocks, run_folder

TEST_SETS = ("clean", "full")
# "best" is the main result, "last" is only for comparison; best_32 exists only if a later epoch was better.
CHECKPOINTS = ("best", "best_32", "last")


def missing_results(epochs, runs_dir):
    """Return the finished networks that are still to be tested, each with a set and a checkpoint."""
    blocks = read_blocks(epochs, runs_dir)
    # Networks with a learning rate that was not chosen are not tested.
    chosen = [run for name, runs in blocks.items() if not name.startswith("learning rates") for run in runs]
    folders = {run_folder(run, runs_dir) for run in chosen if run}
    return [
        (folder, set_name, checkpoint)
        for folder in sorted(folders) for checkpoint in CHECKPOINTS for set_name in TEST_SETS
        if (folder / f"{checkpoint}.pt").exists() and not result_path(folder, set_name, checkpoint).exists()
    ]


def evaluate_all(epochs, data_dir, runs_dir, pause_file):
    """Test the networks one after the other; return the number of failed tests."""
    failed = 0
    missing = missing_results(epochs, runs_dir)
    for number, (folder, set_name, checkpoint) in enumerate(missing, start=1):
        if pause_file.exists():
            break
        name = f"[{number}/{len(missing)}] {folder.name}, {checkpoint}, {set_name}"
        try:
            metrics = evaluate(folder, set_name, checkpoint, data_dir)
        except (Exception, SystemExit) as error:  # one damaged file must not stop the others
            print(f"{name}: [Error] {error}", flush=True)
            failed += 1
        else:
            print(f"{name}: balanced accuracy {metrics['balanced_accuracy']:.4f}", flush=True)
    return failed
