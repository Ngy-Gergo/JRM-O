"""Degradation module: blur, low resolution, noise and JPEG artefacts, each on half of the images."""

import io
import math

import numpy as np
from PIL import Image, ImageFilter

PROBABILITY = 0.5
BLUR_RADIUS_RANGE = (0.5, 2.5)
SMALLEST_SIZE = 32
NOISE_RANGE = (2, 12)
JPEG_QUALITY_RANGE = (30, 90)


def degrade(image, rng):
    """Apply the effects in the order in which a real camera causes them."""
    size = image.size
    if rng.random() < PROBABILITY:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(*BLUR_RADIUS_RANGE)))
    if rng.random() < PROBABILITY:
        # Even on a logarithmic scale: halving the size is as likely from 224 as from 64.
        small = round(math.exp(rng.uniform(math.log(SMALLEST_SIZE), math.log(size[0]))))
        image = image.resize((small, small), Image.BOX)
    if rng.random() < PROBABILITY:
        image = add_noise(image, rng)
    if rng.random() < PROBABILITY:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=rng.randint(*JPEG_QUALITY_RANGE))
        image = Image.open(buffer).convert("RGB")
    return image.resize(size, Image.BILINEAR)


def add_noise(image, rng):
    pixels = np.asarray(image, dtype=np.float32)
    noise = np.random.default_rng(rng.getrandbits(64)).normal(0, rng.uniform(*NOISE_RANGE), pixels.shape)
    return Image.fromarray(np.clip(np.rint(pixels + noise), 0, 255).astype(np.uint8))
