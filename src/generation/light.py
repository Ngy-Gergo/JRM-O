"""Light module: one sun with a fixed or random direction, strength and colour."""

import math

import bpy
from mathutils import Vector

SUN_ANGLE_DEG = 2


def add_light():
    light = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", type="SUN"))
    light.data.angle = math.radians(SUN_ANGLE_DEG)
    bpy.context.collection.objects.link(light)
    return light


def light_values(config, rng=None):
    """Return the fixed light, or a random one if a random generator is given.

    Azimuth 0 is behind the camera, 90 is on the right side of the image.
    Warmth goes from -1 (bluish) through 0 (white) to 1 (yellowish).
    """
    if rng is None:
        return {
            "light_azimuth_deg": config["light_azimuth_deg"],
            "light_elevation_deg": config["light_elevation_deg"],
            "light_strength": config["light_strength"],
            "light_warmth": 0.0,
        }
    return {
        "light_azimuth_deg": round(rng.uniform(0, 360), 3),
        "light_elevation_deg": round(rng.uniform(*config["light_elevation_range_deg"]), 3),
        "light_strength": round(rng.uniform(*config["light_strength_range"]), 3),
        "light_warmth": round(rng.uniform(-1, 1), 3),
    }


def light_color(warmth):
    if warmth >= 0:
        return (1, 1 - 0.15 * warmth, 1 - 0.4 * warmth)
    return (1 + 0.3 * warmth, 1 + 0.1 * warmth, 1)


def place_light(light, values):
    azimuth = math.radians(values["light_azimuth_deg"])
    elevation = math.radians(values["light_elevation_deg"])
    to_light = Vector((
        math.sin(azimuth) * math.cos(elevation),
        -math.cos(azimuth) * math.cos(elevation),
        math.sin(elevation),
    ))
    light.rotation_euler = to_light.to_track_quat("Z", "Y").to_euler()
    light.data.energy = values["light_strength"]
    light.data.color = light_color(values["light_warmth"])
