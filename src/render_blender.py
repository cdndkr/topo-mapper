"""
Stage 2: Headless Blender Cycles Renderer
-----------------------------------------
Run automatically by `generate_map.py` via:
    blender --background --python render_blender.py -- output_map/meta.json

Builds a terrain plane displaced by the 16-bit heightmap, applies a vivid
elevation-based color ramp shader, mixes in the transparent OSM label overlay,
sets up an orthographic top-down camera + low-angle sun lamp, and renders.
"""

import json
import math
import sys
import bpy


# Parse metadata path passed after "--"
meta_path = sys.argv[sys.argv.index("--") + 1]
with open(meta_path, "r") as f:
    meta = json.load(f)

HEIGHTMAP = meta["heightmap_path"]
OVERLAY = meta["overlay_path"]
OUTPUT = meta["render_path"]
RES = meta["res"]
Z_SCALE = meta["z_scale"]
ASPECT = meta["aspect"]

# ---------------------------------------------------------------------------
# Reset Scene & Configure Cycles
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"  # Switch to "GPU" if you configure CUDA/OptiX
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.filepath = OUTPUT
scene.render.image_settings.file_format = "PNG"

# World background (soft warm off-white for subtle ambient fill in shadows)
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.92, 0.90, 0.87, 1.0)
bg.inputs["Strength"].default_value = 0.6

# ---------------------------------------------------------------------------
# Create Terrain Plane + True Displacement via Adaptive Subdivision
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
terrain = bpy.context.active_object
terrain.scale.x = ASPECT
terrain.name = "Terrain"

subsurf = terrain.modifiers.new(name="Subsurf", type="SUBSURF")
subsurf.subdivision_type = "SIMPLE"
subsurf.levels = 4
subsurf.render_levels = 4
# Adaptive subdivision (standard in Cycles 5.0+) dices geometry at render time
subsurf.use_adaptive_subdivision = True
subsurf.dicing_rate = 1.0

# ---------------------------------------------------------------------------
# Build Vivid Hypsometric Elevation Shader + OSM Overlay Composite
# ---------------------------------------------------------------------------
mat = bpy.data.materials.new(name="TerrainMaterial")
mat.use_nodes = True
# Required for true mesh displacement in Cycles
mat.displacement_method = "DISPLACEMENT"

nt = mat.node_tree
nt.nodes.clear()

out_node = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Roughness"].default_value = 0.85

# Heightmap image node (Non-Color so Blender reads raw 16-bit elevation values)
dem_tex = nt.nodes.new("ShaderNodeTexImage")
dem_tex.image = bpy.data.images.load(HEIGHTMAP)
dem_tex.image.colorspace_settings.name = "Non-Color"
dem_tex.extension = "EXTEND"

# Displacement node
disp = nt.nodes.new("ShaderNodeDisplacement")
disp.inputs["Scale"].default_value = Z_SCALE * 0.45
disp.inputs["Midlevel"].default_value = 0.0

# ColorRamp: valley green -> lowland sage -> alpine tan -> rock -> snow
ramp = nt.nodes.new("ShaderNodeValToRGB")
elems = ramp.color_ramp.elements
elems[0].position = 0.0
elems[0].color = (0.14, 0.36, 0.16, 1.0)  # Deep valley green
elems[1].position = 0.35
elems[1].color = (0.38, 0.56, 0.24, 1.0)  # Forest green

e2 = ramp.color_ramp.elements.new(0.62)
e2.color = (0.68, 0.62, 0.40, 1.0)        # Alpine tan
e3 = ramp.color_ramp.elements.new(0.82)
e3.color = (0.48, 0.44, 0.40, 1.0)        # Mountain rock
e4 = ramp.color_ramp.elements.new(0.95)
e4.color = (0.94, 0.95, 0.96, 1.0)        # Snow ridge

# Transparent OSM label/road/river overlay image
ov_tex = nt.nodes.new("ShaderNodeTexImage")
ov_tex.image = bpy.data.images.load(OVERLAY)
ov_tex.extension = "CLIP"

# Mix elevation color with OSM overlay using overlay alpha
mix = nt.nodes.new("ShaderNodeMix")
mix.data_type = "RGBA"

nt.links.new(dem_tex.outputs["Color"], ramp.inputs["Fac"])
nt.links.new(dem_tex.outputs["Color"], disp.inputs["Height"])
nt.links.new(disp.outputs["Displacement"], out_node.inputs["Displacement"])

nt.links.new(ov_tex.outputs["Alpha"], mix.inputs["Factor"])
nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
nt.links.new(ov_tex.outputs["Color"], mix.inputs["B"])
nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

terrain.data.materials.append(mat)

# ---------------------------------------------------------------------------
# Low-Angle Sun Light (Northwest illumination for classic cartographic relief)
# ---------------------------------------------------------------------------
bpy.ops.object.light_add(type="SUN", location=(-10, 10, 10))
sun = bpy.context.active_object
sun.data.energy = 4.0
sun.data.angle = math.radians(1.5)
sun.rotation_euler = (math.radians(52), 0, math.radians(-135))

# ---------------------------------------------------------------------------
# Orthographic Top-Down Camera
# ---------------------------------------------------------------------------
bpy.ops.object.camera_add(location=(0, 0, 20), rotation=(0, 0, 0))
cam = bpy.context.active_object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 10.0 * max(1.0, ASPECT)
scene.camera = cam

# Render final PNG
bpy.ops.render.render(write_still=True)