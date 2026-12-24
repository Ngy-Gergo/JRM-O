"""Tests of the folds, the crop and the effects added when an image is loaded."""

import random
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from src.dataset_tools.make_backgrounds import cut_view, split_panoramas
from src.training import split_dataset
from src.training.background import add_photo
from src.training.crop import INPUT_SIZE, crop_square
from src.training.degradation import degrade
from src.training.load_image import load_image
from src.training.occlusion import cover_part, cut_box, move_box, repeat_edge
from src.training.split_dataset import make_folds, read_vehicle_types

GREEN = (0, 255, 0)
ROW = {
    "relative_path": "car.png", "model_name": "car", "image_index": "3",
    "box_left": "100", "box_top": "200", "box_right": "400", "box_bottom": "300",
}
ALL_MODULES = ["background", "degradation", "occlusion"]


@pytest.fixture
def dataset(tmp_path):
    """One green car on a transparent image, and two plain photos."""
    car = Image.new("RGBA", (512, 512))
    car.paste((*GREEN, 255), (100, 200, 400, 300))
    car.save(tmp_path / "car.png")
    photos = [tmp_path / "red.png", tmp_path / "blue.png"]
    for path, color in zip(photos, ("red", "blue")):
        Image.new("RGB", (300, 300), color).save(path)
    return tmp_path, photos


@pytest.mark.parametrize("car_count", (24, 64))
def test_folds(car_count):
    kinds = ["sedan", "suv", "van", "compact"]
    types = {f"car{number}": kinds[number % 4] for number in range(car_count)}
    folds = make_folds(types, seed=42)
    assert all(set(fold) == set(types) for fold in folds)
    assert set(Counter(car for fold in folds for car, part in fold.items() if part == "test").values()) == {1}
    for fold in folds:
        counts = Counter(fold.values())
        assert abs(counts["test"] - car_count / 5) < 1 and car_count // 15 <= counts["val"] <= car_count // 8
        for kind in kinds:
            tested = sum(part == "test" and types[car] == kind for car, part in fold.items())
            assert abs(tested - car_count / 4 / 5) < 1
    assert folds == make_folds(dict(reversed(types.items())), seed=42)


@pytest.mark.parametrize("table", ("a;sedan\na;suv", "a;seden"))
def test_wrong_vehicle_table_is_an_error(table, tmp_path):
    path = tmp_path / "cars.csv"
    path.write_text("model_name;type\n" + table)
    with pytest.raises(ValueError):
        read_vehicle_types(path)


def test_existing_folds_are_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "cars.csv").write_text("model_name;type\ncar;sedan")
    (tmp_path / "car.glb").touch()
    folds = tmp_path / "folds.csv"
    monkeypatch.setattr("sys.argv", [
        "split_dataset.py", "--models-dir", str(tmp_path),
        "--vehicle-table", str(tmp_path / "cars.csv"), "--output", str(folds),
    ])
    split_dataset.main()
    folds.write_text("the folds of the trained networks")
    with pytest.raises(SystemExit):
        split_dataset.main()
    assert folds.read_text() == "the folds of the trained networks"


def test_crop_keeps_the_car_centred_with_the_margin():
    image = Image.new("RGB", (512, 512))
    image.paste(GREEN, (100, 200, 400, 300))
    green = np.asarray(crop_square(image, (100, 200, 400, 300)))[..., 1] > 127
    columns, rows = np.flatnonzero(green.any(axis=0)), np.flatnonzero(green.any(axis=1))
    assert abs(len(columns) - INPUT_SIZE / 1.1) <= 1 and abs(len(rows) - INPUT_SIZE / 1.1 / 3) <= 1
    assert abs(columns.mean() - 111.5) <= 1 and abs(rows.mean() - 111.5) <= 1


def test_crop_outside_the_image():
    box = (0, 0, 100, 40)
    photo = np.asarray(crop_square(Image.new("RGB", (100, 40), GREEN), box))
    assert (photo == GREEN).all()
    transparent = np.asarray(crop_square(Image.new("RGBA", (100, 40), (*GREEN, 255)), box))
    assert transparent[0, 0, 3] == 0 and transparent[112, 112, 3] == 255


def test_photo_is_behind_the_car(dataset):
    _, photos = dataset
    image = Image.new("RGBA", (10, 10))
    image.paste((*GREEN, 255), (0, 0, 5, 10))
    result = add_photo(image, photos[:1], random.Random(0))
    assert result.getpixel((2, 5)) == GREEN and result.getpixel((8, 5)) == (255, 0, 0)


def test_tiny_box_is_cropped_exactly():
    """In a brightness ramp the left and right side of the crop show the exact position."""
    ramp = Image.fromarray(np.tile(np.arange(200, dtype=np.uint8)[None, :, None], (200, 1, 3)))
    crop = np.asarray(crop_square(ramp, (100.4, 50.6, 125.4, 70)), float)
    pixel = 27.5 / INPUT_SIZE
    assert abs(crop[100, 20, 0] - (99.15 + 20.5 * pixel - 0.5)) <= 0.6
    assert abs(crop[100, -21, 0] - (99.15 + 27.5 - 20.5 * pixel - 0.5)) <= 0.6


def test_cut_car_looks_like_a_real_photo_cut_by_its_edge():
    """Cutting a synthetic car must give the same image as cropping a photo that ends there."""
    photo = Image.fromarray(np.tile((np.arange(512) // 2).astype(np.uint8)[None, :, None], (512, 1, 3)))
    checked = 0
    for seed in range(60):
        box, edge = cut_box((100, 200, 400, 300), random.Random(seed))
        box = tuple(map(round, box))
        if edge is None or box[2] - box[0] > 290:
            continue
        if edge == "right":
            real = crop_square(photo.crop((0, 0, box[2], 512)), box)
        else:
            real = crop_square(photo.crop((box[0], 0, 512, 512)), (0, box[1], box[2] - box[0], box[3]))
        cut = repeat_edge(crop_square(photo, box), box, edge)
        assert np.abs(np.asarray(cut, int) - np.asarray(real, int)).mean() < 0.08
        checked += 1
    assert checked > 10


def test_moved_box_still_contains_most_of_the_car():
    for seed in range(200):
        left, top, right, bottom = move_box((100, 200, 400, 300), random.Random(seed))
        assert left < 135 and right > 365 and top < 220 and bottom > 280


def test_images_without_epoch_have_no_random_change(dataset):
    folder, photos = dataset
    fixed = load_image(folder, ROW, ALL_MODULES, photos, seed=42)
    assert fixed.tobytes() == load_image(folder, ROW, ["background"], photos, seed=42, epoch=5).tobytes()
    assert fixed.size == (INPUT_SIZE, INPUT_SIZE) and fixed.mode == "RGB"


def test_epochs_differ_but_can_be_repeated(dataset):
    folder, photos = dataset
    epochs = [load_image(folder, ROW, ALL_MODULES, photos, 42, epoch).tobytes() for epoch in range(6)]
    assert len(set(epochs)) == 6
    assert epochs == [load_image(folder, ROW, ALL_MODULES, photos, 42, epoch).tobytes() for epoch in range(6)]


def test_load_image_applies_the_modules(dataset):
    folder, photos = dataset
    plain = load_image(folder, ROW, [], photos, 42, epoch=1)
    with_photo = load_image(folder, ROW, ["background"], photos, 42, epoch=1)
    assert plain.getpixel((0, 0)) == (128, 128, 128)
    assert with_photo.getpixel((0, 0)) in ((255, 0, 0), (0, 0, 255))
    for module in ("degradation", "occlusion"):
        epochs = {load_image(folder, ROW, [module], photos, 42, epoch).tobytes() for epoch in range(6)}
        assert len(epochs) > 3
        assert load_image(folder, ROW, [module], photos, 42).tobytes() == plain.tobytes()


def test_modules_do_not_change_each_other(dataset):
    """The photo and the occlusion stay the same whichever other modules are on."""
    folder, photos = dataset
    for seed in range(20):
        only_photo, only_occlusion, both = (
            np.asarray(load_image(folder, ROW, modules, photos, seed, epoch=1))
            for modules in (["background"], ["occlusion"], ["background", "occlusion"])
        )
        photo_color = only_photo[0, 0]
        assert (both == photo_color).all(axis=2).any()
        assert ((only_occlusion == GREEN).all(axis=2) == (both == GREEN).all(axis=2)).all()


def test_effects_keep_the_size():
    image = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), GREEN)
    for seed in range(100):
        changed = degrade(cover_part(image, random.Random(seed)), random.Random(seed))
        assert changed.size == image.size and changed.mode == "RGB"


def test_panorama_parts():
    names = [f"p{number}" for number in range(80)]
    parts = split_panoramas(names, seed=42)
    assert parts == split_panoramas(names[::-1], seed=42)
    assert Counter(parts.values()) == {"train": 56, "val": 8, "test": 16}


def test_view_direction():
    """The middle of the panorama is at yaw 0, a quarter to the right at yaw 90, the sky above."""
    panorama = np.zeros((200, 400, 3), np.uint8)
    panorama[:100, :, 2] = 255
    panorama[:, 195:205, 0] = 255
    panorama[:, 295:305, 1] = 255
    ahead, right = cut_view(panorama, 0, 0, 40), cut_view(panorama, 90, 0, 40)
    middle = len(ahead) // 2
    assert ahead[middle, middle, 0] == 255 and right[middle, middle, 1] == 255
    assert ahead[0, 0, 2] == 255 and ahead[-1, 0, 2] == 0

    # Seen from yaw 80, the stripe at 90 is 10 degrees to the right.
    stripe = np.flatnonzero(cut_view(panorama, 80, 0, 40)[middle, :, 1]).mean() / len(ahead)
    expected = (np.tan(np.radians(10)) / np.tan(np.radians(20)) + 1) / 2
    assert abs(stripe - expected) < 0.01
    # Tilted down the middle shows the ground, tilted up the sky.
    assert cut_view(panorama, 0, -6, 40)[middle, 0, 2] == 0 and cut_view(panorama, 0, 6, 40)[middle, 0, 2] == 255


def test_view_across_the_panorama_edge():
    """Facing backwards, the left half comes from the right end of the panorama."""
    panorama = np.zeros((200, 400, 3), np.uint8)
    panorama[:, 200:, 0] = 255
    behind = cut_view(panorama, 180, 0, 40)
    middle = len(behind) // 2
    assert (behind[middle, :middle - 5, 0] == 255).all() and (behind[middle, middle + 5:, 0] == 0).all()
