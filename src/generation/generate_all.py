"""Render every set with Blender, one after the other, and inspect each finished set."""

import json
import statistics
import subprocess

from src.dataset_tools.inspect_dataset import inspect_dataset
from src.generation.config import PROJECT_ROOT, rendered_sets
from src.generation.metadata_writer import car_metadata_path, is_finished
from src.generation.model_files import find_models

SOURCE_DIR = PROJECT_ROOT / "assets/models"
NORMALIZED_DIR = PROJECT_ROOT / "assets/models_normalized"
NORMALIZATION_CONFIG = PROJECT_ROOT / "configs/normalization_config.json"


def run_blender(blender, script, arguments):
    """Run a generation script in Blender and return its exit code."""
    command = [
        blender, "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", PROJECT_ROOT / "src/generation" / script, "--", *arguments,
    ]
    return subprocess.run([str(part) for part in command], cwd=PROJECT_ROOT).returncode


def check_models(models):
    """Raise an error if a model is unknown, or the normalized models are not up to date."""
    excluded = json.loads(NORMALIZATION_CONFIG.read_text(encoding="utf-8"))["excluded_models"]
    normalized = {path.stem: path for path in find_models(NORMALIZED_DIR, models)}
    if set(normalized) & set(excluded):
        raise ValueError(f"Delete the excluded models from {NORMALIZED_DIR}: {', '.join(excluded)}")

    for source in find_models(SOURCE_DIR):
        if source.stem in excluded or (models and source.stem not in models):
            continue
        if source.stem not in normalized:
            raise ValueError(f"New model: {source.stem}. Run: python run.py normalize")
        if source.stat().st_mtime > normalized[source.stem].stat().st_mtime:
            raise ValueError(f"{source.stem} has changed. Run: python run.py normalize "
                             f"--models {source.stem} --overwrite")


def generate_all(blender, datasets_dir, pause_file, sets, models, config_path):
    """Render and inspect the sets; return the names of the failed ones and whether it was paused."""
    failed = []
    for name in sets or rendered_sets():
        arguments = [
            "--set", name, "--output-dir", datasets_dir / name,
            "--config", config_path, "--pause-file", pause_file,
        ]
        if models:
            arguments += ["--models", *models]

        exit_code = run_blender(blender, "generate_dataset.py", arguments)
        if exit_code != 0:
            failed.append(name)
        if pause_file.exists():
            return failed, True
        if exit_code == 0 and inspect_dataset(datasets_dir / name):
            failed.append(name)
    return failed, False


def print_status(datasets_dir, sets, models):
    """Print the finished cars of each set and estimate the remaining time."""
    model_paths = find_models(NORMALIZED_DIR, models)
    remaining, seconds = 0, []
    for set_name in sets or rendered_sets():
        dataset_dir = datasets_dir / set_name
        finished = [path for path in model_paths if is_finished(path, dataset_dir)]
        for path in finished:
            first_image = dataset_dir / f"images/{path.stem}/{path.stem}_000.png"
            end = car_metadata_path(path, dataset_dir).stat().st_mtime
            seconds.append(end - first_image.stat().st_mtime)
        remaining += len(model_paths) - len(finished)
        print(f"{set_name:<12} {len(finished)}/{len(model_paths)} cars")

    if remaining and seconds:
        print(f"About {remaining * statistics.mean(seconds) / 60:.0f} minutes left")
