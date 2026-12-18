"""
Stage 2: Headless Blender Cycles Renderer
-----------------------------------------
3D Rendering & Cartographic Hillshade Architecture:
1. Scene Reset: Clears Blender's default cube, light, and camera for reproducibility.
2. Device Selection: Configures Cycles ray tracing (tries OptiX GPU first, safely falls
   back to CPU to avoid CUDA 13.5 JIT compilation crashes on WSL2).
3. Geometry & True Displacement:
   - Scales a `size=1.0` plane directly to `(width, height)` matching the orthographic
     camera frustum (no grey border).
   - Subdivides the mesh densely and displaces vertices along +Z using the 16-bit
     `Non-Color` heightmap.
4. Shader Node Graph:
   - `dem_mask_tex` uses `Closest` (nearest-neighbor) interpolation + `GREATER_THAN`
     to separate flat ocean blue from land without linear-filter shoreline bleed.
   - `ramp` applies hypsometric tinting (valley green -> alpine meadow -> rock -> snow).
   - `final_mix` composites transparent `overlay.png` over the shaded terrain.
5. Lighting & Camera:
   - Orthographic top-down camera eliminates perspective distortion.
   - Raking Sun lamp shines from **Northwest (NW) toward Southeast (SE)**—the
     cartographic standard that prevents "relief inversion" (ridges reading as valleys).
"""

import json
import sys
from pathlib import Path

import bpy


def configure_cycles(scene, preferred: str = "AUTO") -> None:
    """Select the fastest stable Cycles compute device (OPTIX -> CPU by default)."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    if preferred == "CPU":
        scene.cycles.device = "CPU"
        print("[Cycles] Using CPU (forced)", flush=True)
        return

    order = [preferred] if preferred in ("OPTIX", "CUDA") else ["OPTIX", "HIP", "METAL", "ONEAPI"]
    for backend in order:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                print(f"[Cycles] Using GPU ({backend}): {gpus[0].name}", flush=True)
                return
        except Exception as e:
            print(f"[Cycles] Backend {backend} unavailable ({e})", flush=True)

    scene.cycles.device = "CPU"
    print("[Cycles] Falling back to CPU", flush=True)


def main() -> None:
    # Blender passes custom CLI arguments after `--`.
    meta_path = Path(sys.argv[sys.argv.index("--") + 1])
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # 1. Clean default scene.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, meta.get("device", "AUTO"))

    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = meta["res"]
    scene.render.resolution_y = meta["res"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = meta["render_path"]

    # Blender 5.0 moved adaptive subdivision dicing rate to scene.cycles settings.
    if hasattr(scene.cycles, "dicing_rate"):
        scene.cycles.dicing_rate = 1.0

    # 2. Create terrain plane matching heightmap aspect ratio.
    #    `primitive_plane_add(size=1.0)` creates a 1×1 unit square (-0.5 to +0.5),
    #    so scaling directly by (width, height, 1.0) fills the camera frustum edge-to-edge.
    aspect = float(meta.get("aspect", 1.0))
    width, height = (10.0 * aspect, 10.0) if aspect >= 1.0 else (10.0, 10.0 / aspect)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "Terrain"
    plane.scale = (width, height, 1.0)
    bpy.ops.object.transform_apply(scale=True)

    # Subdivide densely so true vertex displacement captures sharp mountain ridges.
    subsurf = plane.modifiers.new(name="Subsurf", type="SUBSURF")
    subsurf.subdivision_type = "SIMPLE"
    subsurf.levels = 6
    subsurf.render_levels = 9

    # 3. Build shader node graph.
    mat = bpy.data.materials.new(name="TerrainMaterial")
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Load 16-bit heightmap as `Non-Color` so Blender never applies sRGB gamma curves
    # to linear elevation values (gamma would distort slopes and inflate valleys).
    dem_img = bpy.data.images.load(meta["heightmap_path"])
    dem_img.colorspace_settings.name = "Non-Color"

    # Displacement node pushes vertices along world +Z strictly from DEM height.
    dem_disp_tex = nt.nodes.new("ShaderNodeTexImage")
    dem_disp_tex.image = dem_img
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value = float(meta["z_scale"]) * 0.25
    nt.links.new(dem_disp_tex.outputs["Color"], disp.inputs["Height"])
    nt.links.new(disp.outputs["Displacement"], out_node.inputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"

    # Separate texture node for the crisp ocean mask using `Closest` (nearest-neighbor)
    # interpolation so linear filtering never blends water (0) with adjacent land pixels.
    dem_mask_tex = nt.nodes.new("ShaderNodeTexImage")
    dem_mask_tex.image = dem_img
    dem_mask_tex.interpolation = "Closest"

    water_mask = nt.nodes.new("ShaderNodeMath")
    water_mask.operation = "GREATER_THAN"
    water_mask.inputs[1].default_value = 0.0005  # 0.0 = water, >0 = land
    nt.links.new(dem_mask_tex.outputs["Color"], water_mask.inputs[0])

    # Smooth hypsometric ColorRamp for land elevations only.
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.14, 0.36, 0.16, 1.0)    # Valley green
    elems[1].position = 0.35
    elems[1].color = (0.38, 0.56, 0.24, 1.0)    # Forest green
    e2 = ramp.color_ramp.elements.new(0.62)
    e2.color = (0.68, 0.62, 0.40, 1.0)          # Alpine meadow
    e3 = ramp.color_ramp.elements.new(0.82)
    e3.color = (0.48, 0.44, 0.40, 1.0)          # Exposed rock
    e4 = ramp.color_ramp.elements.new(0.95)
    e4.color = (0.94, 0.95, 0.96, 1.0)          # Snow ridge
    nt.links.new(dem_disp_tex.outputs["Color"], ramp.inputs["Fac"])

    # Mix flat ocean blue (Factor=0) with land ColorRamp (Factor=1).
    ocean_mix = nt.nodes.new("ShaderNodeMix")
    ocean_mix.data_type = "RGBA"
    ocean_mix.inputs[6].default_value = (0.06, 0.18, 0.34, 1.0)  # Deep Puget Sound blue
    nt.links.new(water_mask.outputs["Value"], ocean_mix.inputs[0])
    nt.links.new(ramp.outputs["Color"], ocean_mix.inputs[7])

    # Composite transparent OSM overlay (water ways, rivers, highways, labels) on top.
    ov_img = bpy.data.images.load(meta["overlay_path"])
    ov_tex = nt.nodes.new("ShaderNodeTexImage")
    ov_tex.image = ov_img

    final_mix = nt.nodes.new("ShaderNodeMix")
    final_mix.data_type = "RGBA"
    nt.links.new(ov_tex.outputs["Alpha"], final_mix.inputs[0])
    nt.links.new(ocean_mix.outputs[2], final_mix.inputs[6])
    nt.links.new(ov_tex.outputs["Color"], final_mix.inputs[7])
    nt.links.new(final_mix.outputs[2], bsdf.inputs["Base Color"])

    plane.data.materials.append(mat)

    # 4. Orthographic top-down camera framed tightly to the terrain plane.
    bpy.ops.object.camera_add(location=(0.0, 0.0, 20.0), rotation=(0.0, 0.0, 0.0))
    cam = bpy.context.active_object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(width, height)
    scene.camera = cam

    # 5. Low-angle raking Sun lamp shining from Northwest (NW) toward Southeast (SE).
    #    In Blender's default XYZ Euler order, Z = +2.356 rad (135°) points the sun's
    #    downward -Z ray toward SE—standard cartographic hillshade direction.
    bpy.ops.object.light_add(type="SUN", location=(-10.0, 10.0, 8.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.data.angle = 0.08
    sun.rotation_euler = (0.95, 0.0, 2.356)

    # Ambient world fill so shadowed valleys remain legible.
    world = bpy.data.worlds.new("World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.65, 0.72, 0.80, 1.0)
        bg.inputs[1].default_value = 0.35

    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()