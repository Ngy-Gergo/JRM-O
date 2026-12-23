"""Common starter of the project.

python run.py normalize   normalize the new vehicle models
python run.py data        render and inspect every dataset set
python run.py pause       stop the running task after the current car (from another terminal)
python run.py resume      continue the paused or interrupted task
python run.py status      show the progress
"""

import argparse
import json
import msvcrt
import os
import sys
from pathlib import Path

from src.generation.config import GENERATION_CONFIG, rendered_sets
from src.generation.generate_all import check_models, generate_all, print_status, run_blender

PROJECT_ROOT = Path(__file__).resolve().parent
PATHS = json.loads((PROJECT_ROOT / "configs/paths.json").read_text(encoding="utf-8"))
STATE_DIR = PROJECT_ROOT / ".run"
PAUSE_FILE = STATE_DIR / "pause"
LAST_COMMAND_FILE = STATE_DIR / "last_command.json"
LOCK_FILE = STATE_DIR / "lock"


def parse_args(arguments):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    normalize = commands.add_parser("normalize")
    normalize.add_argument("--models", nargs="+", help="Model names without extension")
    normalize.add_argument("--overwrite", action="store_true")

    data = commands.add_parser("data")
    data.add_argument("--sets", nargs="+", choices=rendered_sets())
    data.add_argument("--models", nargs="+", help="Model names without extension")
    data.add_argument("--data-dir", type=Path, default=Path(PATHS["data_dir"]))
    data.add_argument("--config", type=Path, default=GENERATION_CONFIG)

    for name in ("pause", "resume", "status"):
        commands.add_parser(name)
    return parser.parse_args(arguments)


def acquire_lock():
    """Return the locked file, or None if a task is already running.

    Windows releases the lock when the program ends, even after a crash.
    """
    lock = LOCK_FILE.open("w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        return None
    return lock


def last_command():
    """Return the arguments of the last started data task."""
    if not LAST_COMMAND_FILE.exists():
        sys.exit("No task has been started yet.")
    return json.loads(LAST_COMMAND_FILE.read_text(encoding="utf-8"))


def run_normalize(args):
    arguments = ["--overwrite"] if args.overwrite else []
    if args.models:
        arguments += ["--models", *args.models]
    return run_blender(PATHS["blender"], "normalize_models.py", arguments)


def run_data(args):
    failed, paused = generate_all(
        PATHS["blender"], args.data_dir.resolve() / "datasets", PAUSE_FILE,
        args.sets, args.models, args.config.resolve(),
    )
    if failed:
        print(f"FAILED sets: {', '.join(failed)}. See the errors above.")
    if paused:
        print("Paused. Continue with: python run.py resume")
    elif not failed:
        print("All sets are finished and valid.")
    return 1 if failed else 0


def main():
    arguments = sys.argv[1:]
    args = parse_args(arguments)
    os.chdir(PROJECT_ROOT)  # relative paths mean the same from every folder
    STATE_DIR.mkdir(exist_ok=True)

    if args.command == "pause":
        PAUSE_FILE.touch()
        print("The running task will stop after the current car.")
        return 0
    if args.command == "status":
        args = parse_args(last_command())
        print_status(args.data_dir.resolve() / "datasets", args.sets, args.models)
        return 0

    if args.command == "resume":
        arguments = last_command()
        args = parse_args(arguments)
        PAUSE_FILE.unlink(missing_ok=True)

    lock = acquire_lock()
    if lock is None:
        print("A task is already running.")
        return 0 if sys.argv[1] == "resume" else 1

    with lock:
        if args.command == "normalize":
            return run_normalize(args)
        try:
            check_models(args.models)
        except ValueError as error:
            sys.exit(f"[Error] {error}")
        PAUSE_FILE.unlink(missing_ok=True)
        LAST_COMMAND_FILE.write_text(json.dumps(arguments), encoding="utf-8")
        return run_data(args)


if __name__ == "__main__":
    sys.exit(main())
