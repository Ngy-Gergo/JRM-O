"""Normalize source vehicles: front to +Y, 4.5 m long, centred, standing on z = 0.

Whether a car faces +Y or -Y cannot be measured, so look at the check images:
the "rear" image must show the rear, the "side" image a car facing left.
Add a wrong car to reversed_models in the config, then run again with --overwrite.
"""

import argparse
import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.blender_scene import render_image, reset_scene  # noqa: E402
from src.generation.camera import add_camera, camera_values, place_camera  # noqa: E402
from src.generation.config import load_generation_config  # noqa: E402
from src.generation.light import add_light, light_values, place_light  # noqa: E402
from src.generation.model_files import find_models  # noqa: E402
from src.generation.model_utils import (  # noqa: E402
    CAR_LENGTH_M,
    import_model,
    load_normalized_model,
    turn_vehicle,
    world_vertices,
)
from src.generation.shadow import add_shadow_ground, update_shadow_ground  # noqa: E402


FLAT_HEIGHT_M = 0.02
FLAT_AREA_M2 = 0.5
TINY_SIZE_M = 0.05
MARGIN_M = 0.05
CHECK_VIEWS = {"rear": 0, "side": 90}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "assets/models")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "assets/models_normalized")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/normalization_config.json")
    parser.add_argument("--models", nargs="+", help="Model names without extension")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def bounds_of(meshes):
    """Return the lower and upper corner of the vertices of all meshes."""
    points = [world_vertices(obj) for obj in meshes]
    return np.min([p.min(axis=0) for p in points], axis=0), np.max([p.max(axis=0) for p in points], axis=0)


def split_junk(meshes):
    """Separate the car from ground planes and from tiny parts lying outside it."""
    bounds = {obj: bounds_of([obj]) for obj in meshes}
    sizes = {obj: upper - lower for obj, (lower, upper) in bounds.items()}
    # The unit of the source is unknown: estimate it from the longest part that is not flat.
    longest = max(max(size[:2]) for size in sizes.values() if size[2] > 0.005 * max(size[:2]))
    metre = longest / CAR_LENGTH_M

    def is_flat(obj):
        width, length, height = sizes[obj] / metre
        return height < FLAT_HEIGHT_M and width * length > FLAT_AREA_M2

    def is_tiny(obj):
        return max(sizes[obj]) < TINY_SIZE_M * metre

    body = [obj for obj in meshes if not is_flat(obj) and not is_tiny(obj)]
    lower, upper = bounds_of(body)
    margin = MARGIN_M * metre

    def is_junk(obj):
        low, high = bounds[obj]
        outside = np.any(high < lower - margin) or np.any(low > upper + margin)
        return (is_flat(obj) and high[2] < lower[2] + margin) or (is_tiny(obj) and outside)

    junk = [obj for obj in meshes if is_junk(obj)]
    return [obj for obj in meshes if obj not in junk], junk


def join_meshes(meshes):
    """Bake the transforms and join all parts into one object at the world origin."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True, isolate_users=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    return bpy.context.object


def fit_to_length(vehicle, is_reversed):
    """Turn the length to the Y axis, then scale, centre and ground the car."""
    yaw_deg = 180 if is_reversed else 0
    lower, upper = bounds_of([vehicle])
    if upper[0] - lower[0] > upper[1] - lower[1]:
        yaw_deg += 90
    vehicle.data.transform(Matrix.Rotation(math.radians(yaw_deg), 4, "Z"))

    lower, upper = bounds_of([vehicle])
    centre = (lower + upper) / 2
    move = Matrix.Translation((-centre[0], -centre[1], -lower[2]))
    vehicle.data.transform(Matrix.Scale(CAR_LENGTH_M / (upper[1] - lower[1]), 4) @ move)


def normalize_model(source, output, is_reversed):
    """Write the normalized .glb of one source model."""
    reset_scene()
    meshes = [obj for obj in import_model(source) if obj.type == "MESH" and len(obj.data.polygons)]
    meshes, junk = split_junk(meshes)
    for obj in junk:
        print(f"[Cleanup] {source.stem}: removed {obj.name}")

    vehicle = join_meshes(meshes)
    vehicle.name = source.stem
    fit_to_length(vehicle, is_reversed)
    bpy.ops.export_scene.gltf(filepath=str(output), use_selection=True, export_animations=False)


def render_checks(model_path, checks_dir, config):
    """Load the exported model and render the check views with a ground shadow."""
    reset_scene(config)
    vehicle, vertices = load_normalized_model(model_path)
    camera, light, ground = add_camera(), add_light(), add_shadow_ground()
    light_setting = light_values(config)
    place_light(light, light_setting)
    update_shadow_ground(ground, light_setting, config)

    for name, yaw in CHECK_VIEWS.items():
        turned_vertices = turn_vehicle(vehicle, vertices, yaw)
        place_camera(camera, camera_values(config), turned_vertices, config)
        render_image(checks_dir / f"{model_path.stem}_{name}.png")


def main():
    args = parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    excluded, reversed_models = settings["excluded_models"], settings["reversed_models"]
    find_models(args.input_dir, excluded + reversed_models)  # stops at a misspelled name
    config = load_generation_config()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for source in find_models(args.input_dir, args.models):
        output = args.output_dir / f"{source.stem}.glb"
        if source.stem in excluded:
            continue
        if output.exists() and not args.overwrite:
            print(f"[Skip] {source.stem} is already normalized")
            continue
        print(f"[Normalize] {source.stem}")
        try:
            # Only a model that passed the checks is moved to its final place.
            with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary_dir:
                temporary = Path(temporary_dir) / output.name
                normalize_model(source, temporary, source.stem in reversed_models)
                render_checks(temporary, args.output_dir / "_checks", config)
                temporary.replace(output)
        except Exception:
            traceback.print_exc()
            failed.append(source.stem)

    if failed:
        sys.exit(f"[Error] Failed models: {', '.join(failed)}")
    print("[Done] All models are normalized")


if __name__ == "__main__":
    main()
