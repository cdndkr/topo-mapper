# Topo Mapper

Topo Mapper is a learning project for exploring **cartography and 3D rendering**
as one end-to-end pipeline. It follows a place from geographic coordinates,
elevation, and map features through raster processing and cartographic styling
to a displaced, lit terrain render in Blender.

The goal is to make the transformations visible and understandable, not to hide
them behind a black-box map service.

## A visual tour

These compact previews were made from the Bellevue-area outputs in `output_map/`.
The original generated files, including Blender debug passes, are written to
`output_map/` when the project runs.

<table>
  <tr>
    <th width="50%">1. Elevation data</th>
    <th width="50%">2. Cartographic overlay</th>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/heightmap.png" width="100%" alt="Grayscale 16-bit elevation heightmap; water is black and land relief is brighter"></td>
    <td width="50%"><img src="docs/images/osm-overlay.png" width="100%" alt="Transparent OpenStreetMap overlay with waterways, roads, towns, and peak labels"></td>
  </tr>
  <tr>
    <td valign="top">A normalized height field: zero marks water, and brighter land pixels encode higher elevation. Blender reads this as data, not as a color image.</td>
    <td valign="top">A pixel-aligned vector layer. Its colors and label halos are chosen to stay legible over the terrain.</td>
  </tr>
</table>

<table>
  <tr>
    <th width="50%">3. Shader composite before lighting</th>
    <th width="50%">4. Final Cycles render</th>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/shader-composite.jpg" width="100%" alt="Unlit composite of hypsometric terrain colors, water, and the OSM overlay"></td>
    <td width="50%"><img src="docs/images/final-map.jpg" width="100%" alt="Final shaded-relief topographic map of the Bellevue and Seattle area"></td>
  </tr>
  <tr>
    <td valign="top">The shader combines a land-elevation color ramp, a water mask, and the transparent map overlay.</td>
    <td valign="top">Blender displaces a subdivided plane with the heightmap, then Cycles renders it with directional sunlight and soft world fill.</td>
  </tr>
</table>

## What the pipeline teaches

### Cartography and geospatial data

- Geocoding a place, building a bounding box, and converting between WGS84 and
  Web Mercator.
- Converting XYZ Terrarium elevation tiles into a cropped 16-bit heightmap.
- Keeping raster and vector layers aligned in the same map projection.
- Using a water mask, hypsometric colors, layer order, and label halos to build
  visual hierarchy.

### 3D rendering

- Treating an image texture as linear height data (`Non-Color`) rather than
  display color.
- Connecting texture, displacement, color-ramp, mask, and alpha-compositing
  nodes in a Blender material.
- Building terrain geometry, framing it with an orthographic camera, and
  shaping relief with directional light and Cycles path tracing.
- Comparing intermediate shader passes with the final lit render. Blender saves
  `debug_1_water_mask.png` through `debug_4_albedo_with_overlay.png` alongside
  the final output.

## Requirements

- Python 3.9 or newer
- Blender 5.0 or newer, available as `blender` on your `PATH`
- An internet connection for geocoding, elevation tiles, and OpenStreetMap data

Create a Python virtual environment from the repository root and install the
Python dependencies:

```bash
python3 -m venv .venv-topo-mapper
source .venv-topo-mapper/bin/activate
python -m pip install --upgrade pip
python -m pip install matplotlib numpy osmnx pillow requests
```

## Run the pipeline

From the repository root:

```bash
python src/generate_map.py \
  --location "Bellevue, WA" \
  --bbox_km 60 \
  --res 2048 \
  --out_dir output_map \
  --z_scale 2.5
```

The main outputs are `heightmap.png`, `overlay.png`, `meta.json`, the four
`debug_*.png` shader previews, and `final_map.png`. Use
`python src/generate_map.py --help` to see all options, including the render
device and `--skip_osm` for a terrain-only test.

## Data sources and attribution

Elevation comes from AWS Open Data Terrarium tiles. Geocoding and map features
come from OpenStreetMap through OSMnx and Overpass. Attribute OpenStreetMap
contributors when sharing generated maps; see
[OpenStreetMap's copyright and license page](https://www.openstreetmap.org/copyright).
The MIT license applies to this project's code; source data and generated map
images remain subject to the terms of their respective data providers.

## Project layout

```text
src/
  generate_map.py       # Geospatial processing and cartographic overlay
  render_blender.py     # Blender scene, shader graph, and Cycles render
docs/images/            # Previews used in this README
output_map/             # Generated intermediates, debug passes, and final map
```
