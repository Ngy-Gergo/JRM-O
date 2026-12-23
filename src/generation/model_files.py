"""Find vehicle model files; does not need Blender."""

from pathlib import Path

SUPPORTED_EXTENSIONS = {".glb", ".gltf", ".fbx", ".obj"}


def find_models(models_dir, names=None):
    """Return the model files of a folder in filename order, optionally only the named ones."""
    models = sorted(
        (path for path in Path(models_dir).iterdir() if path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    if names:
        missing = set(names) - {path.stem for path in models}
        if missing:
            raise ValueError(f"Unknown models: {', '.join(sorted(missing))}")
        models = [path for path in models if path.stem in names]
    if not models:
        raise ValueError(f"No supported model files in {models_dir}")
    return models
