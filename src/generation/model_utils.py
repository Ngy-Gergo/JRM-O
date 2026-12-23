"""Import, check and turn vehicle models."""

import math

import bpy
import numpy as np
from mathutils import Matrix


CAR_LENGTH_M = 4.5
NORMALIZED_TOLERANCE_M = 0.005


def import_model(model_path):
    """Import a model into the scene and return the new objects."""
    before = set(bpy.context.scene.objects)
    extension = model_path.suffix.lower()

    if extension in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(model_path))
    elif extension == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(model_path))
    elif extension == ".obj":
        bpy.ops.wm.obj_import(filepath=str(model_path))
    else:
        raise ValueError(f"Unsupported model format: {model_path.name}")

    bpy.context.view_layer.update()
    return [obj for obj in bpy.context.scene.objects if obj not in before]


def world_vertices(obj):
    """Return the mesh vertices of an object in world coordinates as an (N, 3) array."""
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    matrix = np.array(obj.matrix_world)
    return vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def load_normalized_model(model_path):
    """Import a normalized vehicle and return its single mesh object and vertices."""
    meshes = [obj for obj in import_model(model_path) if obj.type == "MESH"]
    if len(meshes) != 1:
        raise ValueError(f"{model_path.name} is not normalized: {len(meshes)} meshes instead of 1")

    vertices = world_vertices(meshes[0])
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    errors = [
        upper[1] - lower[1] - CAR_LENGTH_M,
        lower[0] + upper[0],
        lower[1] + upper[1],
        lower[2],
    ]
    if max(abs(error) for error in errors) > NORMALIZED_TOLERANCE_M:
        raise ValueError(f"{model_path.name} is not normalized: bounds {lower} to {upper}")
    # The importer may leave a transform on the object; bake it so the object starts at zero yaw.
    meshes[0].data.transform(meshes[0].matrix_world)
    meshes[0].parent = None
    meshes[0].matrix_world = Matrix.Identity(4)
    return meshes[0], vertices


def turn_vehicle(vehicle, vertices, yaw_deg):
    """Turn a normalized vehicle around the vertical axis and return its turned vertices."""
    rotation = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    vehicle.matrix_world = rotation
    return vertices @ np.array(rotation)[:3, :3].T
