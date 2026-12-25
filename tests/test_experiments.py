"""Tests of the list of trainings, and of running and testing all of them."""

import json
import subprocess
from types import SimpleNamespace

import pytest

import run
from src.training import evaluate_all, experiments, train_all
from src.training.experiments import best_learning_rate, read_blocks, run_folder

BLOCKS = [
    {"name": "learning rates", "set": ["full"], "classes": [4], "fold": [0], "network": ["resnet18", "swin_t"],
     "learning_rate": [0.0001, 0.0003]},
    {"name": "folds", "set": ["full"], "classes": [4], "fold": [0, 1], "network": ["resnet18", "swin_t"]},
]


@pytest.fixture
def trainings(tmp_path, monkeypatch):
    """Replace train.py: every started run is finished at once, except those named in `broken`."""
    experiments_file = tmp_path / "experiments.json"
    experiments_file.write_text(json.dumps(BLOCKS))
    monkeypatch.setattr(experiments, "EXPERIMENTS_FILE", experiments_file)
    state = SimpleNamespace(started=[], broken=[], runs_dir=tmp_path / "runs", pause_file=tmp_path / "pause")

    def fake_training(command, **options):
        assert options["check"]
        settings = dict(zip(command[2::2], command[3::2]))
        assert (settings["--data-dir"], settings["--output-dir"]) == (str(tmp_path), str(state.runs_dir))
        assert settings["--workers"] == "5"
        name = f"{settings['--network']} {settings['--fold']} {settings['--learning-rate']}"
        state.started.append(name)
        if name in state.broken:
            raise state.error
        # ResNet18 is better with the larger learning rate, Swin-T with the smaller one.
        good = (settings["--learning-rate"] == "0.0003") == (settings["--network"] == "resnet18")
        folder = run_folder({key[2:].replace("-", "_"): value for key, value in list(settings.items())[:6]},
                            state.runs_dir)
        write_run(folder, [(0.5, 1), (0.9 if good else 0.8, 1)])

    monkeypatch.setattr(train_all.subprocess, "run", fake_training)
    state.train = lambda: train_all.train_all(32, 1, 5, tmp_path, state.runs_dir, state.pause_file)
    return state


def write_run(folder, results):
    folder.mkdir(parents=True)
    lines = [f"{number},{accuracy},{loss},60" for number, (accuracy, loss) in enumerate(results, start=1)]
    (folder / "epochs.csv").write_text("epoch,val_accuracy,val_loss,seconds\n" + "\n".join(lines))
    (folder / "best.pt").touch()


def test_the_planned_trainings(monkeypatch):
    """The trainings on real images are not in the list yet."""
    monkeypatch.setattr(experiments, "best_learning_rate", lambda *_: 0.0001)
    blocks = read_blocks(32, experiments.PROJECT_ROOT)
    assert [len(runs) for runs in blocks.values()] == [28, 35, 35, 28, 35, 65, 40, 15, 5, 10, 10]
    names = {run_folder(run, experiments.PROJECT_ROOT).name for runs in blocks.values() for run in runs}
    assert len(names) == 262 and sum("_32epochs_" in name for name in names) == 247
    assert sum("_64epochs_" in name for name in names) == 15


def test_learning_rate_is_chosen_by_accuracy_then_loss(tmp_path):
    runs = [{"set": "full", "classes": 4, "fold": 0, "network": "resnet18", "learning_rate": rate, "epochs": 32}
            for rate in (3e-5, 1e-4, 3e-4)]
    results = [[(0.8, 0.1), (0.9, 0.5)], [(0.9, 0.3), (0.7, 0.2)], [(0.85, 0.01)]]
    for run, result in zip(runs, results):
        assert best_learning_rate("resnet18", "full", runs, tmp_path) is None
        write_run(run_folder(run, tmp_path), result)
    assert best_learning_rate("resnet18", "full", runs, tmp_path) == 1e-4
    assert best_learning_rate("swin_t", "full", runs, tmp_path) is None

    # The clean set gets its own learning rate, as soon as it is in the list; the other sets use that of the full set.
    clean = [run | {"set": "clean"} for run in runs]
    assert best_learning_rate("resnet18", "clean", runs, tmp_path) == 1e-4
    assert best_learning_rate("resnet18", "clean", runs + clean, tmp_path) is None
    for run, result in zip(clean, (results[0], results[2], results[1])):
        write_run(run_folder(run, tmp_path), result)
    assert best_learning_rate("resnet18", "clean", runs + clean, tmp_path) == 3e-4
    assert best_learning_rate("resnet18", "light", runs + clean, tmp_path) == 1e-4


def test_all_runs_use_the_best_learning_rate_and_run_once(trainings):
    assert trainings.train() == 0
    assert trainings.started == [
        "resnet18 0 0.0001", "resnet18 0 0.0003", "swin_t 0 0.0001", "swin_t 0 0.0003",
        "resnet18 1 0.0003", "swin_t 1 0.0001",
    ]
    assert trainings.train() == 0 and len(trainings.started) == 6


@pytest.mark.parametrize("error", (OSError(), subprocess.CalledProcessError(1, "train.py")))
def test_a_failed_run_does_not_stop_the_others(trainings, error):
    trainings.broken, trainings.error = ["swin_t 0 0.0003"], error
    # The run itself, and the two runs of Swin-T that have no learning rate.
    assert trainings.train() == 3 and trainings.started.count("swin_t 0 0.0003") == 2
    assert trainings.started[-1] == "resnet18 1 0.0003"
    trainings.broken = []
    assert trainings.train() == 0 and trainings.started[-2:] == ["swin_t 0 0.0003", "swin_t 1 0.0001"]


def test_pause_and_status(trainings, monkeypatch, capsys):
    finish = train_all.subprocess.run

    def finish_and_pause(*arguments, **settings):
        trainings.pause_file.touch()
        return finish(*arguments, **settings)

    monkeypatch.setattr(train_all.subprocess, "run", finish_and_pause)
    assert trainings.train() == 0 and len(trainings.started) == 1
    capsys.readouterr()
    train_all.print_training_status(32, 2, trainings.runs_dir)
    # 3 runs with a known and 4 with an unknown learning rate, 2 minutes each, 2 at a time.
    assert capsys.readouterr().out.splitlines() == [
        "learning rates         1/4 runs", "folds                  0/4 runs", "About 0.1 hours left",
    ]


def test_every_chosen_network_is_tested_once(trainings, monkeypatch):
    trainings.train()
    tested = []

    def fake_evaluate(folder, set_name, checkpoint, data_dir):
        tested.append((folder.name.split("_lr")[0], set_name, checkpoint))
        evaluate_all.result_path(folder, set_name, checkpoint).touch()
        return {"balanced_accuracy": 1}

    monkeypatch.setattr(evaluate_all, "evaluate", fake_evaluate)
    longer = next(trainings.runs_dir.glob("*resnet18_fold1*"))
    (longer / "best_32.pt").touch()
    (longer / "last.pt").touch()
    arguments = 32, trainings.runs_dir, trainings.runs_dir, trainings.pause_file
    trainings.pause_file.touch()
    assert evaluate_all.evaluate_all(*arguments) == 0 and not tested
    trainings.pause_file.unlink()
    assert evaluate_all.evaluate_all(*arguments) == 0
    runs = [f"full_4classes_{network}_fold{fold}" for network in ("resnet18", "swin_t") for fold in (0, 1)]
    expected = [(run, set_name, "best") for run in runs for set_name in ("clean", "full")]
    expected += [(runs[1], set_name, checkpoint) for checkpoint in ("best_32", "last") for set_name in ("clean", "full")]
    assert sorted(tested) == sorted(expected)
    assert evaluate_all.evaluate_all(*arguments) == 0 and len(tested) == 12


def test_a_failed_test_does_not_stop_the_others(trainings, monkeypatch):
    trainings.train()
    tested = []

    def broken_evaluate(folder, set_name, checkpoint, data_dir):
        tested.append(folder)
        raise SystemExit("damaged") if len(tested) == 1 else RuntimeError("damaged")

    monkeypatch.setattr(evaluate_all, "evaluate", broken_evaluate)
    assert evaluate_all.evaluate_all(32, trainings.runs_dir, trainings.runs_dir, trainings.pause_file) == 8
    assert len(tested) == 8


def test_training_options_of_the_common_starter(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(train_all, "train_all", lambda *arguments: seen.append(arguments) or 0)
    run.run_train(run.parse_args(["train", "--epochs", "64", "--parallel", "3", "--workers", "5",
                                  "--data-dir", str(tmp_path / "a"), "--output-dir", str(tmp_path / "b")]))
    assert seen == [(64, 3, 5, tmp_path / "a", tmp_path / "b", run.PAUSE_FILE)]
