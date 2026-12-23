"""Camera module: fixed or random distance and height; the lens keeps the car the same size."""

import bpy
import numpy as np
from mathutils import Vector


def add_camera():
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    bpy.context.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    camera.data.clip_end = 1000
    return camera


def camera_values(config, rng=None):
    """Return the fixed camera, or a random one if a random generator is given."""
    if rng is None:
        return {
            "camera_distance_m": config["camera_distance_m"],
            "camera_height_m": config["camera_height_m"],
        }
    return {
        "camera_distance_m": round(rng.uniform(*config["camera_distance_range_m"]), 3),
        "camera_height_m": round(rng.uniform(*config["camera_height_range_m"]), 3),
    }


def place_camera(camera, values, vertices, config):
    """Place the camera, then choose the lens so that every car has the same size in the image.

    Returns the lens and the pixel box of the car, measured on its projected vertices.
    """
    camera.location = (0, -values["camera_distance_m"], values["camera_height_m"])
    direction = Vector((0, 0, config["camera_target_z_m"])) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Camera coordinates: x to the right, y up, the view direction is -z.
    rotation = np.array(camera.rotation_euler.to_matrix())
    local = (vertices - np.array(camera.location)) @ rotation
    x, y = local[:, 0] / -local[:, 2], local[:, 1] / -local[:, 2]

    left, right, bottom, top = x.min(), x.max(), y.min(), y.max()

    # Zoom to the longer side and shift the sensor to the centre: neither changes the perspective.
    sensor = camera.data.sensor_width
    lens = config["frame_fill"] * sensor / max(right - left, top - bottom)
    shift_x = (left + right) / 2 * lens / sensor
    shift_y = (bottom + top) / 2 * lens / sensor
    camera.data.lens = lens
    camera.data.shift_x = shift_x
    camera.data.shift_y = shift_y

    size = config["image_size"]
    return {
        "camera_lens_mm": round(float(lens), 3),
        "box_left": round(float(size * (0.5 + left * lens / sensor - shift_x)), 2),
        "box_top": round(float(size * (0.5 - top * lens / sensor + shift_y)), 2),
        "box_right": round(float(size * (0.5 + right * lens / sensor - shift_x)), 2),
        "box_bottom": round(float(size * (0.5 - bottom * lens / sensor + shift_y)), 2),
    }
