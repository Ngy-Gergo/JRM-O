"""Tests of the parts of the generator that do not need Blender."""

import json
from collections import Counter

import pytest
from PIL import Image

from src.dataset_tools.inspect_dataset import find_errors
from src.generation import config as config_module
from src.generation.config import load_generation_config, load_set_config, rendered_sets
from src.generation.label_utils import CLASS_NAMES, yaw_to_label
from src.generation.metadata_writer import METADATA_COLUMNS, read_metadata, write_metadata
from src.generation.sampling import image_rng, image_yaw, images_per_model

CONFIG = load_generation_config()


@pytest.mark.parametrize("count", (4, 8, 16))
def test_class_centres_and_borders(count):
    sector = 360 / count
    for index, name in enumerate(CLASS_NAMES[count]):
        centre = index * sector
        assert yaw_to_label(centre, count) == name
        assert yaw_to_label((centre - sector / 2) % 360, count) == name
        assert yaw_to_label(centre + sector / 2 - 0.001, count) == name


def test_four_classes_match_the_first_dataset():
    expected = {0: "leaving", 90: "moving_left", 180: "approaching", 270: "moving_right"}
    assert {yaw: yaw_to_label(yaw) for yaw in expected} == expected


@pytest.mark.parametrize("count", (4, 8, 16))
def test_every_car_has_equal_classes(count):
    total = images_per_model(CONFIG)
    for car in ("a", "b", "c"):
        labels = Counter(yaw_to_label(image_yaw(CONFIG, car, i), count) for i in range(total))
        assert set(labels.values()) == {total // count}


def test_random_values_are_repeatable_and_independent():
    first = image_rng(42, "car", 0, "light").random()
    assert first == image_rng(42, "car", 0, "light").random()
    others = [(43, "car", 0, "light"), (42, "car2", 0, "light"), (42, "car", 1, "light"), (42, "car", 0, "camera")]
    assert first not in [image_rng(*other).random() for other in others]


def test_rendered_sets():
    assert rendered_sets() == ["camera", "clean", "full", "light", "shadow"]


@pytest.mark.parametrize("content", (
    {"render_modules": ["ligth"], "load_modules": []},
    {"render_moduls": [], "load_modules": []},
    {"render_modules": []},
))
def test_misspelled_set_config_is_an_error(content, tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "SETS_DIR", tmp_path)
    (tmp_path / "bad.json").write_text(json.dumps(content))
    with pytest.raises(ValueError):
        load_set_config("bad")


def test_misspelled_generation_config_is_an_error(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**CONFIG, "image_sise": 512}))
    with pytest.raises(ValueError, match="image_sise"):
        load_generation_config(path)


@pytest.fixture
def dataset(tmp_path):
    """A small valid set with one car, drawn as a rectangle."""
    config = {**CONFIG, "image_size": 64, "render_modules": []}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "images/car").mkdir(parents=True)
    rows = []
    for index in range(images_per_model(config)):
        yaw = image_yaw(config, "car", index)
        path = f"images/car/car_{index:03d}.png"
        image = Image.new("RGBA", (64, 64))
        image.paste((index, 0, 0, 255), (8, 16, 56, 48))
        image.save(tmp_path / path)
        rows.append({
            **dict.fromkeys(METADATA_COLUMNS, 0),
            "relative_path": path, "model_name": "car", "image_index": index, "yaw_deg": yaw,
            **{f"label_{count}": yaw_to_label(yaw, count) for count in (4, 8, 16)},
            "box_left": 8, "box_top": 16, "box_right": 56, "box_bottom": 48,
        })
    write_metadata(tmp_path / "metadata.csv", rows)
    return tmp_path


def test_valid_dataset_has_no_errors(dataset):
    assert find_errors(dataset)[0] == []


@pytest.mark.parametrize("column, value, message", (
    ("yaw_deg", "123.4", "wrong yaw_deg"),
    ("label_16", "yaw_180.0", "label_16"),
    ("label_8", "leaving_left", "the 8 classes are not equally large"),
    ("box_left", "20", "larger than its box"),
    ("box_right", "63", "smaller than its box"),
    ("image_index", "1", "missing or repeated image_index"),
))
def test_wrong_metadata_is_found(dataset, column, value, message):
    rows = read_metadata(dataset / "metadata.csv")
    rows[0][column] = value
    write_metadata(dataset / "metadata.csv", rows)
    assert any(message in error for error in find_errors(dataset)[0])


def test_wrong_images_are_found(dataset):
    images = sorted((dataset / "images/car").iterdir())
    images[0].unlink()
    images[1].write_bytes(images[1].read_bytes()[:60])
    images[2].write_bytes(images[3].read_bytes())
    Image.new("RGBA", (64, 64)).save(images[4])
    Image.new("RGB", (64, 64)).save(images[5])
    (dataset / "images/car/extra.png").write_bytes(b"")
    errors = "\n".join(find_errors(dataset)[0])
    for message in ("missing image", "unreadable image", "identical images",
                    "empty image", "wrong image format", "not in metadata.csv"):
        assert message in errors
