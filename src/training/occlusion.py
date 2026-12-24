"""Occlusion module: inaccurate box, car cut off by the image edge, covered part.

Each effect is applied to half of the images.
"""

import math

import numpy as np
from PIL import Image

from src.training.crop import square_around

PROBABILITY = 0.5
MOVE_SHARE = 0.05
RESIZE_SHARE = 0.10
LARGEST_CUT = 0.30
COVERED_AREA_RANGE = (0.05, 0.25)
COVER_SHAPE_RANGE = (0.3, 3.3)


def move_box(box, rng):
    """Move and resize the box a little, like an inaccurate detector."""
    if rng.random() >= PROBABILITY:
        return box
    left, top, right, bottom = box
    side = max(right - left, bottom - top)
    centre_x = (left + right) / 2 + side * rng.uniform(-MOVE_SHARE, MOVE_SHARE)
    centre_y = (top + bottom) / 2 + side * rng.uniform(-MOVE_SHARE, MOVE_SHARE)
    scale = 1 + rng.uniform(-RESIZE_SHARE, RESIZE_SHARE)
    half_width, half_height = (right - left) / 2 * scale, (bottom - top) / 2 * scale
    return centre_x - half_width, centre_y - half_height, centre_x + half_width, centre_y + half_height


def cut_box(box, rng):
    """Cut off the left or right part of the box, as if the image ended there.

    Returns the box of the visible part and the side of the image edge (None if nothing is cut).
    """
    if rng.random() >= PROBABILITY:
        return box, None
    left, top, right, bottom = box
    cut = (right - left) * rng.uniform(0, LARGEST_CUT)
    if rng.random() < 0.5:
        return (left + cut, top, right, bottom), "left"
    return (left, top, right - cut, bottom), "right"


def repeat_edge(image, box, edge):
    """Repeat the last visible column beyond the image edge, as crop_square does with real photos."""
    if edge is None:
        return image
    square_left, _, side = square_around(box)
    pixels = np.array(image)
    if edge == "left":
        column = math.ceil((box[0] - square_left) / side * image.width)
        pixels[:, :column] = pixels[:, column:column + 1]
    else:
        column = math.floor((box[2] - square_left) / side * image.width)
        pixels[:, column:] = pixels[:, column - 1:column]
    return Image.fromarray(pixels)


def cover_part(image, rng):
    """Cover a random rectangle with a random colour."""
    if rng.random() >= PROBABILITY:
        return image
    size = image.width
    area = size * size * rng.uniform(*COVERED_AREA_RANGE)
    shape = math.exp(rng.uniform(*map(math.log, COVER_SHAPE_RANGE)))
    width, height = min(size, round(math.sqrt(area * shape))), min(size, round(math.sqrt(area / shape)))
    left, top = rng.randint(0, size - width), rng.randint(0, size - height)
    color = tuple(rng.randint(0, 255) for _ in range(3))
    image = image.copy()
    image.paste(color, (left, top, left + width, top + height))
    return image
