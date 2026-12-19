"""
Stage 2: Headless Blender Cycles Renderer (`src/render_blender.py`)
==================================================================
Turns Stage 1's two 2D PNGs (`heightmap.png`, `overlay.png`) into a lit,
hillshaded 3D topographic map (`final_map.png`) using Blender Cycles.

------------------------------------------------------------------
1. Core Concepts
------------------------------------------------------------------
- Scene Graph (Outliner) vs. Shader Node Graph (Material):
  * Scene Graph     : Hierarchy of 3D objects in world space (`Terrain`, `Camera`, `Sun`).
  * Material        : Container attached to a mesh (`plane.data.materials.append(mat)`).
                      Can be shared across many objects like a reusable shader class.
  * Shader Node Graph: Dataflow DAG *inside* a Material. Each node is a processing
                      step (texture read, math, color ramp, mix); links pass data
                      left-to-right per vertex/pixel.
- Vertex vs. Pixel:
  * Vertex : 3D corner `(x, y, z)` of a mesh polygon (quad/triangle).
  * Pixel  : 2D sample in an image (input texture or final rendered PNG).
- Texture & Color Space:
  * `heightmap.png` is linear **data** (`Non-Color`)—no sRGB gamma warping.
  * `overlay.png` is **color + alpha** (`sRGB`).
- Shading (BSDF):
  * Evaluates a Bidirectional Scattering Distribution Function (here `Principled BSDF`)
    to decide how light scatters off a surface (matte vs. glossy).

------------------------------------------------------------------
2. Rendering Pipeline (Left -> Right)
------------------------------------------------------------------
  heightmap.png (16-bit, Non-Color)
    ├─[TexImage: Linear]──► [Displacement] ───────────────────► Output (Displacement)
    │    │                    (pushes 3D vertices along +Z)
    │    └────────────────► [ColorRamp] ──(land RGB)────────┐
    │                                                       ▼
    └─[TexImage: Closest]─► [Math > 0.0005] ──(0/1 mask)──► [Mix RGBA: ocean_mix]
                                                            │
  overlay.png (RGBA) ─────► [TexImage] ──(Color + Alpha)──► [Mix RGBA: final_mix]
                                                            │
                                                            ▼
                                                    [Principled BSDF] ──► Output (Surface)
                                                            │
                                                            ▼
                                          [Cycles Backward Path Tracing]
                                            (Ortho Cam + NW->SE Sun + World Fill)
                                                            │
                                                            ▼
                                                      final_map.png

------------------------------------------------------------------
3. How Cycles Backward Ray Tracing Works
------------------------------------------------------------------
  1. Primary Rays  : Ortho camera fires parallel rays down `-Z` for every pixel.
  2. Intersection  : Finds the first displaced terrain triangle each ray hits.
  3. Shading (BSDF): Evaluates the node graph for `Base Color` and `Roughness`.
  4. Shadow Rays   : Checks line-of-sight to the NW->SE Sun; blocked = shadow.
  5. World Fill    : Gathers soft ambient sky light so shadows stay legible.
  6. Averaging     : Repeats `samples` times/pixel, averages, then denoises.

------------------------------------------------------------------
4. Debug Outputs
------------------------------------------------------------------
  Before the final render, `render_debug_pass()` temporarily wires key node
  outputs into an unlit `ShaderNodeEmission` (1 sample) and saves:
    - debug_1_water_mask.png          (binary land/water mask)
    - debug_2_hypsometric_ramp.png    (raw elevation ColorRamp)
    - debug_3_ocean_mix.png           (ocean blue + land ramp)
    - debug_4_albedo_with_overlay.png (unlit composite before shadows)
"""

import json
import sys
from pathlib import Path

import bpy


def configure_cycles(scene, preferred: str = "AUTO") -> None:
    """Select the fastest stable Cycles backend (`OPTIX` -> `CPU` by default)."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    if preferred == "CPU":
        scene.cycles.device = "CPU"
        print("[Cycles] Using CPU (forced)", flush=True)
        return

    # OptiX uses NVIDIA RT cores; CUDA is excluded from AUTO due to WSL2 JIT crashes.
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
    # Blender consumes its own CLI flags; user arguments start after `--`.
    meta_path = Path(sys.argv[sys.argv.index("--") + 1])
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # ------------------------------------------------------------------
    # Step 1: Scene Reset & Render Settings
    # ------------------------------------------------------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)  # Drop default cube/light/camera.
    scene = bpy.context.scene
    configure_cycles(scene, meta.get("device", "AUTO"))

    scene.cycles.samples = 32          # Rays averaged per pixel.
    scene.cycles.use_denoising = True  # Smooths Monte Carlo grain.
    scene.render.resolution_x = meta["res"]
    scene.render.resolution_y = meta["res"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = meta["render_path"]

    # Blender 5.0 moved adaptive subdivision dicing rate to scene.cycles.
    if hasattr(scene.cycles, "dicing_rate"):
        scene.cycles.dicing_rate = 1.0

    # ------------------------------------------------------------------
    # Step 2: Geometry & Subdivision (Scene Graph)
    # ------------------------------------------------------------------
    # Right-handed Z-up: +X = East, +Y = North, +Z = Elevation.
    aspect = float(meta.get("aspect", 1.0))
    width, height = (10.0 * aspect, 10.0) if aspect >= 1.0 else (10.0, 10.0 / aspect)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "Terrain"

    # Match camera frustum edge-to-edge, then bake scale into vertex coords
    # so non-uniform scaling never distorts normals or displacement.
    plane.scale = (width, height, 1.0)
    bpy.ops.object.transform_apply(scale=True)

    # Subdivide 1 quad into 4^9 = 262,144 micro-quads at render time.
    # `SIMPLE` preserves crisp rectangular map borders.
    subsurf = plane.modifiers.new(name="Subsurf", type="SUBSURF")
    subsurf.subdivision_type = "SIMPLE"
    subsurf.levels = 6
    subsurf.render_levels = 9

    # ------------------------------------------------------------------
    # Step 3: Material & Shader Node Graph
    # ------------------------------------------------------------------
    mat = bpy.data.materials.new(name="TerrainMaterial")
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")

    # Principled BSDF: Roughness 0.85 gives matte rock/foliage (0=mirror, 1=chalk).
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Load 16-bit DEM as linear `Non-Color` data.
    dem_img = bpy.data.images.load(meta["heightmap_path"])
    dem_img.colorspace_settings.name = "Non-Color"

    # 3a. True Vertex Displacement (pushes vertices along +Z for real shadows).
    dem_disp_tex = nt.nodes.new("ShaderNodeTexImage")
    dem_disp_tex.image = dem_img
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value = float(meta["z_scale"]) * 0.25
    nt.links.new(dem_disp_tex.outputs["Color"], disp.inputs["Height"])
    nt.links.new(disp.outputs["Displacement"], out_node.inputs["Displacement"])
    mat.displacement_method = "DISPLACEMENT"

    # 3b. Binary Water Mask (`Closest` prevents linear shoreline bleed).
    dem_mask_tex = nt.nodes.new("ShaderNodeTexImage")
    dem_mask_tex.image = dem_img
    dem_mask_tex.interpolation = "Closest"

    water_mask = nt.nodes.new("ShaderNodeMath")
    water_mask.operation = "GREATER_THAN"
    water_mask.inputs[1].default_value = 0.0005  # 0.0 = water, >0 = land.
    nt.links.new(dem_mask_tex.outputs["Color"], water_mask.inputs[0])

    # 3c. Hypsometric ColorRamp (normalized elevation [0..1] -> land RGB).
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

    # 3d. Ocean/Land Mix: (1 - Factor) * ColorA + Factor * ColorB.
    ocean_mix = nt.nodes.new("ShaderNodeMix")
    ocean_mix.data_type = "RGBA"
    ocean_mix.inputs[6].default_value = (0.06, 0.18, 0.34, 1.0)  # Deep Puget Sound blue
    nt.links.new(water_mask.outputs["Value"], ocean_mix.inputs[0])
    nt.links.new(ramp.outputs["Color"], ocean_mix.inputs[7])

    # 3e. Composite transparent OSM overlay on top using its Alpha channel.
    ov_img = bpy.data.images.load(meta["overlay_path"])
    ov_tex = nt.nodes.new("ShaderNodeTexImage")
    ov_tex.image = ov_img

    final_mix = nt.nodes.new("ShaderNodeMix")
    final_mix.data_type = "RGBA"
    nt.links.new(ov_tex.outputs["Alpha"], final_mix.inputs[0])
    nt.links.new(ocean_mix.outputs[2], final_mix.inputs[6])
    nt.links.new(ov_tex.outputs["Color"], final_mix.inputs[7])
    nt.links.new(final_mix.outputs[2], bsdf.inputs["Base Color"])

    # Attach Material (and its node graph) to the Terrain object.
    plane.data.materials.append(mat)

    # ------------------------------------------------------------------
    # Step 4: Orthographic Camera (Parallel Rays, No Perspective Leaning)
    # ------------------------------------------------------------------
    bpy.ops.object.camera_add(location=(0.0, 0.0, 20.0), rotation=(0.0, 0.0, 0.0))
    cam = bpy.context.active_object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(width, height)
    scene.camera = cam

    # ------------------------------------------------------------------
    # Step 5: Lighting (NW -> SE Sun + Soft World Fill)
    # ------------------------------------------------------------------
    # SUN has parallel rays from infinity; only `rotation_euler` matters.
    # Z = 2.356 rad (135°) points rays NW -> SE to avoid relief inversion.
    bpy.ops.object.light_add(type="SUN", location=(-10.0, 10.0, 8.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.data.angle = 0.08
    sun.rotation_euler = (0.95, 0.0, 2.356)

    world = bpy.data.worlds.new("World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.65, 0.72, 0.80, 1.0)
        bg.inputs[1].default_value = 0.35

    # ------------------------------------------------------------------
    # Step 6: Debug Snapshots & Final Render
    # ------------------------------------------------------------------
    def render_debug_pass(socket, filename: str, samples: int = 1) -> None:
        """Temporarily route any node output to flat Emission and save a PNG."""
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(socket, emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])

        old_samples = scene.cycles.samples
        old_path = scene.render.filepath
        scene.cycles.samples = samples
        scene.render.filepath = str(meta_path.parent / filename)
        bpy.ops.render.render(write_still=True)

        # Restore main BSDF link and render settings.
        nt.nodes.remove(emit)
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        scene.cycles.samples = old_samples
        scene.render.filepath = old_path

    render_debug_pass(water_mask.outputs["Value"], "debug_1_water_mask.png")
    render_debug_pass(ramp.outputs["Color"], "debug_2_hypsometric_ramp.png")
    render_debug_pass(ocean_mix.outputs[2], "debug_3_ocean_mix.png")
    render_debug_pass(final_mix.outputs[2], "debug_4_albedo_with_overlay.png")

    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()