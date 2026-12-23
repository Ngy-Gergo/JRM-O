"""Render one dataset set in Blender, car by car.

A car is finished when its file exists in <output-dir>/metadata/. Finished cars are skipped,
so an interrupted or paused run continues where it stopped.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import bpy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.blender_scene import render_image, reset_scene  # noqa: E402
from src.generation.camera import add_camera, camera_values, place_camera  # noqa: E402
from src.generation.config import (  # noqa: E402
    GENERATION_CONFIG,
    load_generation_config,
    load_set_config,
)
from src.generation.label_utils import yaw_to_label  # noqa: E402
from src.generation.light import add_light, light_values, place_light  # noqa: E402
from src.generation.metadata_writer import (  # noqa: E402
    car_metadata_path,
    is_finished,
    read_metadata,
    write_metadata,
)
from src.generation.model_files import find_models  # noqa: E402
from src.generation.model_utils import load_normalized_model, turn_vehicle  # noqa: E402
from src.generation.sampling import image_rng, image_yaw, images_per_model  # noqa: E402
from src.generation.shadow import add_shadow_ground, update_shadow_ground  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True, help="Name of a file in configs/sets")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "assets/models_normalized")
    parser.add_argument("--models", nargs="+", help="Model names without extension")
    parser.add_argument("--config", type=Path, default=GENERATION_CONFIG)
    parser.add_argument("--pause-file", type=Path, help="Stop before the next car if this file exists")
    return parser.parse_args(argv)


def check_same_config(output_dir, config, modules):
    """Save the settings of the set, or stop if it was started with different ones."""
    settings = {
        "render_modules": sorted(modules), "blender_version": bpy.app.version_string, **config,
    }
    path = output_dir / "config.json"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        temporary.replace(path)
    elif json.loads(path.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"{path} has different settings. Use a new output folder.")


def render_model(model_path, output_dir, config, modules):
    """Render every image of one car, then write its metadata."""
    name = model_path.stem
    reset_scene(config)
    vehicle, vertices = load_normalized_model(model_path)
    camera, light = add_camera(), add_light()
    ground = add_shadow_ground() if "shadow" in modules else None

    rows = []
    for index in range(images_per_model(config)):
        def module_rng(module):
            return image_rng(config["seed"], name, index, module) if module in modules else None

        yaw = image_yaw(config, name, index)
        light_setting = light_values(config, module_rng("light"))
        camera_setting = camera_values(config, module_rng("camera"))

        turned_vertices = turn_vehicle(vehicle, vertices, yaw)
        place_light(light, light_setting)
        framing = place_camera(camera, camera_setting, turned_vertices, config)
        if ground is not None:
            update_shadow_ground(ground, light_setting, config)

        relative_path = f"images/{name}/{name}_{index:03d}.png"
        render_image(output_dir / relative_path)
        rows.append({
            "relative_path": relative_path,
            "model_name": name,
            "image_index": index,
            "yaw_deg": yaw,
            **{f"label_{count}": yaw_to_label(yaw, count) for count in (4, 8, 16)},
            **framing,
            **camera_setting,
            **light_setting,
        })

    write_metadata(car_metadata_path(model_path, output_dir), rows)


def main():
    args = parse_args()
    config = load_generation_config(args.config)
    modules = load_set_config(args.set)["render_modules"]
    models = find_models(args.models_dir, args.models)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    check_same_config(args.output_dir, config, modules)
    # Written again at the end, so an unfinished set never has a list that looks complete.
    (args.output_dir / "metadata.csv").unlink(missing_ok=True)

    failed = []
    for number, model_path in enumerate(models, start=1):
        if is_finished(model_path, args.output_dir):
            continue
        if args.pause_file and args.pause_file.exists():
            print("[Paused]")
            break
        print(f"[Render] {args.set}: {model_path.stem} ({number}/{len(models)})", flush=True)
        try:
            render_model(model_path, args.output_dir, config, modules)
        except Exception:
            traceback.print_exc()
            failed.append(model_path.stem)

    if failed:
        sys.exit(f"[Error] {args.set}: failed models: {', '.join(failed)}")

    if not all(is_finished(path, args.output_dir) for path in models):
        return

    finished = [path for path in find_models(args.models_dir) if is_finished(path, args.output_dir)]
    rows = [row for path in finished for row in read_metadata(car_metadata_path(path, args.output_dir))]
    write_metadata(args.output_dir / "metadata.csv", rows)
    print(f"[Done] {args.set}: {len(rows)} images of {len(finished)} cars")


if __name__ == "__main__":
    main()
