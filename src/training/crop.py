"""Cut the same kind of square around the car from synthetic and real images."""

import math

import numpy as np
from PIL import Image

MARGIN = 0.10
INPUT_SIZE = 224


def square_around(box):
    """Return the left, top and side of the square: 10% larger than the longer side of the box."""
    left, top, right, bottom = box
    side = max(right - left, bottom - top) * (1 + MARGIN)
    return (left + right - side) / 2, (top + bottom - side) / 2, side


def crop_square(image, box):
    """Cut the square around the box and resize it to the input size of the networks.

    Outside the image a transparent image stays transparent, a normal photo repeats its edge pixels.
    """
    left, top, side = square_around(box)
    # Cut whole pixels first; the resize then takes the exact square, which matters for tiny cars.
    first_column, first_row, size = math.floor(left), math.floor(top), math.ceil(side) + 1
    if image.mode == "RGBA":
        cut = image.crop((first_column, first_row, first_column + size, first_row + size))
    else:
        columns = np.clip(np.arange(first_column, first_column + size), 0, image.width - 1)
        rows = np.clip(np.arange(first_row, first_row + size), 0, image.height - 1)
        cut = Image.fromarray(np.asarray(image.convert("RGB"))[rows][:, columns])
    left, top = left - first_column, top - first_row
    return cut.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR, box=(left, top, left + side, top + side))
