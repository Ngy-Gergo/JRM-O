"""Reproducible random values for every image."""

import math
import random


def image_rng(seed, model_name, index, module):
    """Return a generator that depends only on the image and the module.

    Switching a module on, or adding a new car, therefore never changes other values.
    """
    return random.Random(f"{seed}/{model_name}/{index}/{module}")


def images_per_model(config):
    return config["angle_bins"] * config["images_per_bin"]


def image_yaw(config, model_name, index):
    """Return a random yaw inside the angle bin of the image, rounded down to 0.001 degree."""
    bin_index = index // config["images_per_bin"]
    position = image_rng(config["seed"], model_name, index, "yaw").random()
    return math.floor((bin_index + position) * 360 / config["angle_bins"] * 1000) / 1000
