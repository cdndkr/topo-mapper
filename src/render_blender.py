"""
Stage 2: Headless Blender Cycles Renderer (Blender 5.0+ Compatible)
"""

import json
import math
import sys
import bpy


def configure_render_device(scene, preferred: str = "AUTO") -> str:
    """
    Configure Cycles compute device.
    `preferred`: "AUTO" (tries OPTIX -> HIP -> METAL -> ONEAPI -> CPU; skips raw CUDA
    on CUDA 13+ drivers where Blender 5.0 JIT-compiles), "OPTIX", "CUDA", or "CPU".
    """
    preferred = preferred.upper()
    if preferred == "CPU":
        scene.cycles.device = "CPU"
        print("[Cycles] Forced CPU rendering.", flush=True)
        return "CPU"

    backends = (
        ("OPTIX", "HIP", "METAL", "ONEAPI")
        if preferred == "AUTO"
        else (preferred,)
    )
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in backends:
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devices = [d for d in prefs.devices if d.type == backend]
                if gpu_devices:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    names = ", ".join(d.name for d in gpu_devices)
                    print(f"[Cycles] Using GPU ({backend}): {names}", flush=True)
                    return f"GPU ({backend})"
            except Exception:
                continue
    except Exception as e:
        print(f"[Cycles] GPU probe warning: {e}", flush=True)

    scene.cycles.device = "CPU"
    print("[Cycles] Falling back to CPU.", flush=True)
    return "CPU"


meta_path = sys.argv[sys.argv.index("--") + 1]
with open(meta_path, "r") as f:
    meta = json.load(f)

HEIGHTMAP = meta["heightmap_path"]
OVERLAY = meta["overlay_path"]
OUTPUT = meta["render_path"]
RES = meta["res"]
Z_SCALE = meta["z_scale"]
ASPECT = meta["aspect"]
DEVICE = meta.get("device", "AUTO")

# 1. Reset Scene & Configure Cycles
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
configure_render_device(scene, preferred=DEVICE)
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.cycles.dicing_rate = 1.0
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.filepath = OUTPUT
scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("World")
scene.world = world
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.92, 0.90, 0.87, 1.0)
bg.inputs["Strength"].default_value = 0.6

# 2. Terrain Mesh + Adaptive Subdivision
bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
terrain = bpy.context.active_object
terrain.scale.x = ASPECT
terrain.name = "Terrain"

subsurf = terrain.modifiers.new(name="Subsurf", type="SUBSURF")
subsurf.subdivision_type = "SIMPLE"
subsurf.levels = 4
subsurf.render_levels = 4
subsurf.use_adaptive_subdivision = True

# 3. Shader, True Displacement & OSM Overlay Graph
mat = bpy.data.materials.new(name="TerrainMaterial")
mat.displacement_method = "DISPLACEMENT"

nt = mat.node_tree
nt.nodes.clear()

out_node = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Roughness"].default_value = 0.85

dem_tex = nt.nodes.new("ShaderNodeTexImage")
dem_tex.image = bpy.data.images.load(HEIGHTMAP)
dem_tex.image.colorspace_settings.name = "Non-Color"
dem_tex.extension = "EXTEND"

disp = nt.nodes.new("ShaderNodeDisplacement")
disp.inputs["Scale"].default_value = Z_SCALE * 0.45
disp.inputs["Midlevel"].default_value = 0.0

ramp = nt.nodes.new("ShaderNodeValToRGB")
elems = ramp.color_ramp.elements
elems[0].position = 0.0
elems[0].color = (0.06, 0.18, 0.34, 1.0)    # Ocean / Puget Sound (strictly height = 0)
elems[1].position = 0.002
elems[1].color = (0.14, 0.36, 0.16, 1.0)    # Deep valley green (land > 0)

e2 = ramp.color_ramp.elements.new(0.35)
e2.color = (0.38, 0.56, 0.24, 1.0)          # Forest green
e3 = ramp.color_ramp.elements.new(0.62)
e3.color = (0.68, 0.62, 0.40, 1.0)          # Alpine tan / meadow
e4 = ramp.color_ramp.elements.new(0.82)
e4.color = (0.48, 0.44, 0.40, 1.0)          # Exposed mountain rock
e5 = ramp.color_ramp.elements.new(0.95)
e5.color = (0.94, 0.95, 0.96, 1.0)          # Snow ridge

ov_tex = nt.nodes.new("ShaderNodeTexImage")
ov_tex.image = bpy.data.images.load(OVERLAY)
ov_tex.extension = "CLIP"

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

# 4. Northwest Sun Lamp
bpy.ops.object.light_add(type="SUN", location=(-10, 10, 10))
sun = bpy.context.active_object
sun.data.energy = 4.0
sun.data.angle = math.radians(1.5)
sun.rotation_euler = (math.radians(52), 0, math.radians(-135))

# 5. Orthographic Top-Down Camera
bpy.ops.object.camera_add(location=(0, 0, 20), rotation=(0, 0, 0))
cam = bpy.context.active_object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 10.0 * max(1.0, ASPECT)
scene.camera = cam

bpy.ops.render.render(write_still=True)