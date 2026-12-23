"""Load the generation and set configs; every misspelled or missing key is an error."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATION_CONFIG = PROJECT_ROOT / "configs/generation_config.json"
SETS_DIR = PROJECT_ROOT / "configs/sets"

GENERATION_KEYS = {
    "seed", "angle_bins", "images_per_bin", "image_size", "render_samples", "frame_fill",
    "ambient_strength",
    "camera_distance_m", "camera_height_m", "camera_target_z_m",
    "camera_distance_range_m", "camera_height_range_m",
    "light_azimuth_deg", "light_elevation_deg", "light_strength",
    "light_elevation_range_deg", "light_strength_range",
}
RENDER_MODULES = {"light", "camera", "shadow"}
LOAD_MODULES = {"background", "degradation", "occlusion"}


def check_names(found, expected, source):
    """Raise an error that lists the unknown and the missing names."""
    unknown, missing = set(found) - set(expected), set(expected) - set(found)
    if unknown or missing:
        raise ValueError(f"{source}: unknown {sorted(unknown)}, missing {sorted(missing)}")


def load_generation_config(path=GENERATION_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    check_names(config, GENERATION_KEYS, path)
    return config


def load_set_config(name):
    """Load one set: it either renders its own images or uses the images of another set."""
    path = SETS_DIR / f"{name}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    source_key = "images_from" if "images_from" in config else "render_modules"
    check_names(config, {source_key, "load_modules"}, path)
    for key, allowed in (("render_modules", RENDER_MODULES), ("load_modules", LOAD_MODULES)):
        unknown = set(config.get(key, [])) - allowed
        if unknown:
            raise ValueError(f"{path}: unknown {key} {sorted(unknown)}")
    return config


def rendered_sets():
    """Return the names of the sets that have to be rendered."""
    names = sorted(path.stem for path in SETS_DIR.glob("*.json"))
    return [name for name in names if "render_modules" in load_set_config(name)]
