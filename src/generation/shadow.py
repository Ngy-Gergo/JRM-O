"""Shadow module: a ground plane that is invisible except where the car shades it.

EEVEE has no shadow catcher, so the material compares the light reaching the ground with
the light of an unshaded ground, and shows only the missing part as transparent black.
"""

import math

import bpy

from src.generation.light import light_color

GROUND_SIZE_M = 60
LUMINANCE = (0.2126, 0.7152, 0.0722)


def add_shadow_ground():
    bpy.ops.mesh.primitive_plane_add(size=GROUND_SIZE_M)
    ground = bpy.context.object
    material = bpy.data.materials.new("ShadowGround")
    material.use_nodes = True
    material.surface_render_method = "BLENDED"
    ground.data.materials.append(material)

    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    to_rgb = nodes.new("ShaderNodeShaderToRGB")
    to_grey = nodes.new("ShaderNodeRGBToBW")
    visible_light = nodes.new("ShaderNodeMath")
    visible_light.name = "VisibleLight"
    visible_light.operation = "DIVIDE"
    visible_light.use_clamp = True
    # The images are composited in sRGB, so the darkening is converted from linear light.
    to_srgb = nodes.new("ShaderNodeMath")
    to_srgb.operation = "POWER"
    to_srgb.inputs[1].default_value = 1 / 2.2
    black = nodes.new("ShaderNodeEmission")
    black.inputs["Color"].default_value = (0, 0, 0, 1)
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputMaterial")

    links.new(diffuse.outputs[0], to_rgb.inputs[0])
    links.new(to_rgb.outputs["Color"], to_grey.inputs[0])
    links.new(to_grey.outputs[0], visible_light.inputs[0])
    links.new(visible_light.outputs[0], to_srgb.inputs[0])
    links.new(to_srgb.outputs[0], mix.inputs[0])
    links.new(black.outputs[0], mix.inputs[1])
    links.new(transparent.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs["Surface"])
    return ground


def update_shadow_ground(ground, light_setting, config):
    """Tell the material how bright the unshaded ground is under the current light."""
    color = light_color(light_setting["light_warmth"])
    grey = sum(weight * channel for weight, channel in zip(LUMINANCE, color))
    elevation = math.radians(light_setting["light_elevation_deg"])
    sun = light_setting["light_strength"] * math.sin(elevation) * grey / math.pi
    nodes = ground.active_material.node_tree.nodes
    nodes["VisibleLight"].inputs[1].default_value = sun + config["ambient_strength"]
