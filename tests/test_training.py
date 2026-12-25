"""Tests of the networks, the training, the evaluation and the metrics."""

import csv
import json

import pytest
import torch
from PIL import Image
from torchvision import models

from src.generation.label_utils import yaw_to_label
from src.generation.metadata_writer import METADATA_COLUMNS, write_metadata
from src.training import dataset, evaluate, network, train
from src.training.dataset import OrientationDataset, fixed_batches, train_batches
from src.training.metrics import angle_errors, calculate_metrics
from src.training.network import NETWORK_WEIGHTS, create_network

PARTS = {"car_a": "train", "car_b": "val", "car_c": "test"}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Three cars with 16 images each, one car in every part of fold 0."""
    images = tmp_path / "datasets/clean"
    images.mkdir(parents=True)
    (images / "config.json").write_text('{"seed": 42}')
    rows = []
    for car in PARTS:
        for index in range(16):
            yaw = index * 22.5
            image = Image.new("RGBA", (64, 64))
            image.paste((index * 16, 100, 0, 255), (8, 16, 56, 48))
            image.save(images / f"{car}_{index}.png")
            rows.append(dict.fromkeys(METADATA_COLUMNS, "") | {
                "relative_path": f"{car}_{index}.png", "model_name": car, "image_index": index, "yaw_deg": yaw,
                **{f"label_{count}": yaw_to_label(yaw, count) for count in (4, 8, 16)},
                "box_left": 8, "box_top": 16, "box_right": 56, "box_bottom": 48,
            })
    write_metadata(images / "metadata.csv", rows)

    for part, color in zip(("train", "val", "test"), ("red", "lime", "blue")):
        photos = tmp_path / "backgrounds" / part
        photos.mkdir(parents=True)
        Image.new("RGB", (8, 8), color).save(photos / "photo.jpg")

    folds = tmp_path / "folds.csv"
    folds.write_text("model_name,fold_0\n" + "\n".join(f"{car},{part}" for car, part in PARTS.items()))
    monkeypatch.setattr(dataset, "FOLDS_FILE", folds)
    return tmp_path


@pytest.fixture
def run(data_dir, monkeypatch):
    """Return functions that start the two programs with a small untrained network."""
    monkeypatch.setattr(train, "BATCH_SIZE", 4)
    monkeypatch.setattr(train, "create_network", lambda name, count: create_network(name, count, pretrained=False))

    def start(program, *arguments):
        monkeypatch.setattr("sys.argv", ["program", "--data-dir", str(data_dir), *arguments])
        program.main()

    def start_training(*arguments):
        start(train, "--set", "occlusion", "--fold", "0", "--network", "mobilenet_v3_small", "--classes", "8",
              "--learning-rate", "0.001", "--epochs", "3", "--workers", "0",
              "--output-dir", str(data_dir / "runs"), *arguments)
        return next(path for path in (data_dir / "runs").iterdir() if not path.name.endswith("_unfinished"))

    return start_training, lambda run_dir, *arguments: start(evaluate, "--run-dir", str(run_dir), *arguments)


def test_metrics_calculated_by_hand():
    """4 images of a (3 right, 1 seen as b), 2 of b (1 right, 1 seen as a), none of c, 1 of d (seen as c)."""
    yaws, classes, predicted = [0, 10, 350, 40, 90, 100, 270], [0, 0, 0, 0, 1, 1, 3], [0, 0, 0, 1, 1, 0, 2]
    result = calculate_metrics(yaws, classes, predicted, list("abcd"))
    assert result["confusion_matrix"] == [[3, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
    assert result["images"] == 7 and result["accuracy"] == pytest.approx(4 / 7)
    assert result["balanced_accuracy"] == pytest.approx((3 / 4 + 1 / 2 + 0) / 3)
    assert result["macro_precision"] == pytest.approx((3 / 4 + 1 / 2 + 0) / 3)
    # F1 = 2 * precision * recall / (precision + recall)
    assert result["macro_f1"] == pytest.approx((3 / 4 + 1 / 2 + 0) / 3)
    assert result["classes"]["c"]["accuracy"] is None and result["classes"]["d"]["accuracy"] == 0
    # The errors are 0, 10, 10, 50, 0, 100 and 90 degrees.
    assert result["median_angle_error_deg"] == 10


def test_f1_when_precision_and_recall_differ():
    result = calculate_metrics([0] * 5, [0, 0, 0, 0, 1], [0, 1, 1, 1, 1], ["a", "b"])
    assert result["classes"]["a"] == {"images": 4, "accuracy": 0.25, "precision": 1, "f1": pytest.approx(0.4)}
    assert result["classes"]["b"] == {"images": 1, "accuracy": 1, "precision": 0.25, "f1": pytest.approx(0.4)}


def test_angle_error_goes_the_shorter_way():
    assert angle_errors([350, 5, 180, 359], [0, 15, 0, 8], 16).tolist() == [10, 27.5, 180, 179]


@pytest.mark.parametrize("name", NETWORK_WEIGHTS)
def test_only_the_last_layer_is_new(name):
    original = models.get_model(name, weights=None).state_dict()
    ours = create_network(name, 5, pretrained=False).state_dict()
    assert list(ours) == list(original)
    changed = [key for key in ours if ours[key].shape != original[key].shape]
    assert changed == list(ours)[-2:] and all(ours[key].shape[0] == 5 for key in changed)


def test_training_starts_from_the_fixed_weights(monkeypatch):
    used = {}

    def fake_model(name, weights):
        used[name] = weights
        return torch.nn.Sequential(torch.nn.Linear(2, 2))

    monkeypatch.setattr(network.models, "get_model", fake_model)
    for name in NETWORK_WEIGHTS:
        create_network(name, 4)
    assert used == NETWORK_WEIGHTS


def test_dataset_has_only_the_cars_and_classes_of_its_part(data_dir):
    part = OrientationDataset("clean", ["car_b"], "val", 4, data_dir)
    assert {row["model_name"] for row in part.rows} == {"car_b"} and len(part) == 16
    assert part.classes == [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0]
    image, class_index = part[5]
    assert image.shape == (3, 224, 224) and class_index == 1
    with pytest.raises(ValueError):
        OrientationDataset("clean", ["car_b", "unknown"], "val", 4, data_dir)


def test_background_photos_come_from_the_same_part(data_dir):
    for channel, part in enumerate(("train", "val", "test")):
        image, _ = OrientationDataset("background", ["car_a"], part, 4, data_dir)[0]
        assert image[:, 0, 0].argmax() == channel


def test_fixed_images_have_no_occlusion_and_are_normalized(data_dir):
    occlusion, clean = (OrientationDataset(name, ["car_b"], "val", 4, data_dir) for name in ("occlusion", "clean"))
    assert all(torch.equal(occlusion[index][0], clean[index][0]) for index in range(16))
    grey = torch.tensor([(128 / 255 - 0.485) / 0.229, (128 / 255 - 0.456) / 0.224, (128 / 255 - 0.406) / 0.225])
    assert torch.allclose(clean[0][0][:, 0, 0], grey)


def test_every_epoch_has_every_image_once_and_new_effects(data_dir):
    """The loader processes live through all epochs, so they must be told the epoch."""
    images = OrientationDataset("occlusion", ["car_a"], "train", 16, data_dir)
    epochs = {}
    for workers in (0, 2):
        batches = train_batches(images, 4, 42, workers)
        for epoch in (1, 2):
            batches.sampler.epoch = epoch
            pixels, classes = map(torch.cat, zip(*batches))
            assert sorted(classes.tolist()) == list(range(16))
            epochs[workers, epoch] = classes, pixels[classes.argsort()]
    for epoch in (1, 2):
        assert all(torch.equal(a, b) for a, b in zip(epochs[0, epoch], epochs[2, epoch]))
    assert not torch.equal(epochs[2, 1][0], epochs[2, 2][0])
    assert len(train_batches(images, 5, 42, 0)) == 3  # the last image alone is left out
    assert not torch.equal(next(iter(train_batches(images, 16, 1, 0)))[1], epochs[2, 1][0])  # another seed
    changed = (epochs[2, 1][1] != epochs[2, 2][1]).flatten(1).any(1)
    assert changed.sum() > 10


def test_validation_images_are_fixed_and_in_order(data_dir):
    images = OrientationDataset("occlusion", ["car_b"], "val", 16, data_dir)
    first, second = fixed_batches(images, 5), fixed_batches(images, 5)
    assert torch.cat([classes for _, classes in first]).tolist() == list(range(16))
    assert all(torch.equal(a[0], b[0]) for a, b in zip(first, second))


def test_learning_rate():
    shares = [train.learning_rate_share(step, 10, 30) for step in range(300)]
    assert shares[0] == 0.05 and shares[19] == 1 and shares[20] == 1
    assert shares[160] == pytest.approx(0.5) and 0 < shares[-1] < 0.001
    assert shares[:20] == sorted(shares[:20]) and shares[20:] == sorted(shares[20:], reverse=True)


def test_train_epoch_is_plain_gradient_descent():
    """Compared with updates written out by hand; the learning rate halves after every batch."""
    layer = torch.nn.Linear(3, 2)
    weight, bias = (value.detach().clone().requires_grad_() for value in (layer.weight, layer.bias))
    batches = [(torch.randn(4, 3), torch.tensor([0, 1, 1, 0])) for _ in range(3)]
    optimizer = torch.optim.SGD(layer.parameters(), 0.5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 ** step)
    layer.eval()
    loss, accuracy = train.train_epoch(layer, batches, optimizer, scheduler, "cpu")
    assert layer.training

    losses, correct = [], 0
    for step, (images, classes) in enumerate(batches):
        outputs = images @ weight.T + bias
        losses.append(-outputs.log_softmax(1)[range(4), classes].mean())
        correct += (outputs.argmax(1) == classes).sum().item()
        steps = torch.autograd.grad(losses[-1], (weight, bias))
        weight, bias = ((value - 0.5 * 0.5 ** step * change).detach().requires_grad_()
                        for value, change in zip((weight, bias), steps))
    assert torch.allclose(layer.weight, weight) and torch.allclose(layer.bias, bias)
    assert loss == pytest.approx(sum(losses).item() / 3) and accuracy == correct / 12


def test_training_gets_the_right_images_epochs_and_learning_rates(run, monkeypatch):
    parts, epochs, rates = [], [], []
    real_epoch = train.train_epoch

    def recorded_dataset(set_name, cars, part, *others):
        parts.append((set_name, cars, part))
        return OrientationDataset(set_name, cars, part, *others)

    def recorded_epoch(network, batches, optimizer, scheduler, device):
        epochs.append(batches.sampler.epoch)
        result = real_epoch(network, batches, optimizer, scheduler, device)
        rates.append(optimizer.param_groups[0]["lr"])
        return result

    monkeypatch.setattr(train, "OrientationDataset", recorded_dataset)
    monkeypatch.setattr(train, "train_epoch", recorded_epoch)
    run[0]()
    assert parts == [("occlusion", ["car_a"], "train"), ("occlusion", ["car_b"], "val")]
    assert epochs == [1, 2, 3]
    # 16 images in batches of 4: 4 steps in an epoch, and the first 2 epochs are the warm-up.
    assert rates == pytest.approx([0.001 * 5 / 8, 0.001, 0])


def test_smaller_selections_are_inside_the_larger_ones():
    cars = [f"car{number}" for number in range(45)]
    small, large = dataset.some_cars(cars, 15, 0), dataset.some_cars(cars[::-1], 30, 0)
    assert len(set(small)) == 15 and len(set(large)) == 30 and set(small) < set(large) < set(cars)
    assert set(small) != set(dataset.some_cars(cars, 15, 1))
    with pytest.raises(ValueError):
        dataset.some_cars(cars, 46, 0)


def test_fewer_training_cars_change_only_the_training_part():
    arguments = ["--set", "full", "--network", "resnet18", "--classes", "4", "--learning-rate", "1", "--fold", "1"]
    every = train.select_cars(train.parse_args(arguments))
    fewer = train.select_cars(train.parse_args([*arguments, "--train-cars", "15"]))
    assert len(every["train"]) == 45 and len(fewer["train"]) == 15 and set(fewer["train"]) < set(every["train"])
    assert (fewer["val"], fewer["test"]) == (every["val"], every["test"])


def test_fewer_training_images_come_evenly_from_every_car(data_dir):
    def kept(count, fold=0):
        images = OrientationDataset("clean", list(PARTS), "train", 4, data_dir)
        images.keep_images(count, fold)
        assert images.classes == [int((float(row["yaw_deg"]) + 45) // 90) % 4 for row in images.rows]
        return [row["relative_path"] for row in images.rows]

    small, large = kept(10), kept(20)
    assert sorted(sum(car in path for path in small) for car in PARTS) == [3, 3, 4]
    assert len(large) == 20 and set(small) < set(large) and kept(10) == small != kept(10, 1)
    with pytest.raises(ValueError):
        kept(49)


def test_image_split_has_every_car_in_every_part():
    for car in ("car_a", "car_b"):
        parts = [dataset.image_part(car, index, 1) for index in range(64)]
        assert [parts.count(part) for part in ("train", "val", "test")] == [45, 6, 13]
        assert parts != [dataset.image_part(car, index, 2) for index in range(64)]


def test_image_split_run_never_tests_a_training_image(run, data_dir, monkeypatch):
    arguments = ["--set", "clean", "--network", "mobilenet_v3_small", "--classes", "4", "--learning-rate", "0.001",
                 "--epochs", "1", "--workers", "0", "--image-split", "--seed", "3", "--data-dir", str(data_dir)]
    run_dir = data_dir / "run"
    run_dir.mkdir()
    loaded = []
    monkeypatch.setattr(train, "OrientationDataset", lambda *a: loaded.append(OrientationDataset(*a)) or loaded[-1])
    train.train(train.parse_args(arguments), run_dir)
    evaluate.evaluate(run_dir, "clean", data_dir=data_dir)
    with (run_dir / "test_clean_best.csv").open() as csv_file:
        tested = {row["relative_path"] for row in csv.DictReader(csv_file)}
    trained, validated = ({row["relative_path"] for row in images.rows} for images in loaded)
    assert tested and trained and validated and len(tested | trained | validated) == 48
    assert len(tested) + len(trained) + len(validated) == 48
    assert {row["model_name"] for row in loaded[0].rows} == set(PARTS)


def test_train_and_evaluate(run, data_dir):
    start_training, start_evaluation = run
    run_dir = start_training()
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["cars"] == {"train": ["car_a"], "val": ["car_b"], "test": ["car_c"]}
    with (run_dir / "epochs.csv").open() as csv_file:
        epochs = list(csv.DictReader(csv_file))
    assert [row["epoch"] for row in epochs] == ["1", "2", "3"]
    best = max(epochs, key=lambda row: (float(row["val_accuracy"]), -float(row["val_loss"])))
    assert torch.load(run_dir / "best.pt")["epoch"] == int(best["epoch"])
    assert torch.load(run_dir / "last.pt")["epoch"] == 3

    # Later changes of the folds must not bring a training car into the test.
    dataset.FOLDS_FILE.write_text("model_name,fold_0\ncar_a,test")
    start_evaluation(run_dir, "--set", "clean", "--checkpoint", "last")
    with (run_dir / "test_clean_last.csv").open() as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 16 and {row["model_name"] for row in rows} == {"car_c"}
    for row in rows:
        assert row["true_class"] == yaw_to_label(float(row["yaw_deg"]), 8)
        probabilities = {name[2:]: float(value) for name, value in row.items() if name.startswith("p_")}
        assert len(probabilities) == 8 and sum(probabilities.values()) == pytest.approx(1, abs=1e-5)
        assert max(probabilities, key=probabilities.get) == row["predicted_class"]
    confusion = json.loads((run_dir / "test_clean_last.json").read_text())["confusion_matrix"]
    for row in rows:
        names = settings["class_names"]
        confusion[names.index(row["true_class"])][names.index(row["predicted_class"])] -= 1
    assert not any(map(any, confusion))
    accuracy = sum(row["true_class"] == row["predicted_class"] for row in rows) / 16
    assert json.loads((run_dir / "test_clean_last.json").read_text())["accuracy"] == pytest.approx(accuracy)


def test_training_never_stops_early(run, monkeypatch):
    """The best validation result is in epoch 2, but the training goes on to the last epoch."""
    qualities = iter([1, 3, 2, 3, 1, 2, 2, 2, 2, 2, 2, 2])

    def fake_predict(network, batches, device):
        return torch.eye(8) * next(qualities), torch.arange(8)

    monkeypatch.setattr(train, "predict", fake_predict)
    run_dir = run[0]("--epochs", "12")
    assert len((run_dir / "epochs.csv").read_text().splitlines()) == 1 + 12
    assert torch.load(run_dir / "best.pt")["epoch"] == 2 and torch.load(run_dir / "last.pt")["epoch"] == 12


@pytest.mark.parametrize("qualities, best, early", (([1, 2, 3, 4], 4, 2), ([1, 3, 2, 2], 2, None)))
def test_best_of_the_early_epochs_is_kept(run, monkeypatch, qualities, best, early):
    """Kept only if a later epoch is better; here the first 2 epochs are the early ones."""
    results = iter(qualities)
    monkeypatch.setattr(train, "EARLY_EPOCHS", 2)
    monkeypatch.setattr(train, "predict", lambda *_: (torch.eye(8) * next(results), torch.arange(8)))
    run_dir = run[0]("--epochs", "4")
    assert torch.load(run_dir / "best.pt")["epoch"] == best
    assert (run_dir / "best_2.pt").exists() == (early is not None)
    if early:
        assert torch.load(run_dir / "best_2.pt")["epoch"] == early


def test_finished_results_are_not_overwritten(run):
    start_training, start_evaluation = run
    run_dir = start_training()
    start_evaluation(run_dir, "--set", "clean")
    assert (run_dir / "test_clean_best.json").exists()  # the best network is tested by default
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(SystemExit):
        start_training()
    with pytest.raises(SystemExit):
        start_evaluation(run_dir, "--set", "clean")
    assert before == {path.name: path.read_bytes() for path in run_dir.iterdir()}


def test_evaluation_refuses_unfinished_runs_and_changed_classes(run, monkeypatch):
    start_training, start_evaluation = run
    run_dir = start_training()
    changed = {8: tuple(reversed(evaluate.CLASS_NAMES[8]))}
    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(evaluate, "CLASS_NAMES", changed)
        start_evaluation(run_dir, "--set", "clean")
    (run_dir / "last.pt").unlink()
    with pytest.raises(SystemExit):
        start_evaluation(run_dir, "--set", "clean")
    assert not list(run_dir.glob("test_*"))


def test_finished_training_is_kept_if_only_the_renaming_failed(run):
    start_training, _ = run
    first = start_training()
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    first.rename(first.with_name(first.name + "_unfinished"))
    assert start_training() == first
    assert before == {path.name: path.read_bytes() for path in first.iterdir()}


def test_interrupted_training_starts_again(run):
    """The second training gives the same result as an uninterrupted one."""
    start_training, _ = run
    first = start_training()
    weights = torch.load(first / "last.pt")["network"]
    finished = first.rename(first.with_name(first.name + "_unfinished"))
    (finished / "last.pt").unlink()
    again = start_training()
    assert again == first and not finished.exists()
    assert all(torch.equal(value, weights[name]) for name, value in torch.load(again / "last.pt")["network"].items())
