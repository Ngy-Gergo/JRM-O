"""Empty Blender scene, render settings and rendering."""

import bpy


def reset_scene(config=None):
    """Start from an empty file; with a config also set up the render settings."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if config is not None:
        setup_render(config)
        setup_ambient_light(config["ambient_strength"])


def setup_render(config):
    """Square RGBA PNG with a transparent background, rendered with EEVEE."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = config["render_samples"]
    scene.render.resolution_x = config["image_size"]
    scene.render.resolution_y = config["image_size"]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"


def setup_ambient_light(strength):
    """Light the scene evenly with white light from every direction."""
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (1, 1, 1, 1)
    background.inputs["Strength"].default_value = strength


def render_image(path):
    path.unlink(missing_ok=True)
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    if not path.is_file():
        raise OSError(f"Blender could not write {path}")
