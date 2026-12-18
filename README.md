# Topo Mapper

Topo Mapper generates a shaded-relief topographic map for a named location. It
downloads elevation tiles, adds selected OpenStreetMap features as a transparent
overlay, then renders a displaced terrain surface with Blender.

## Requirements

- Python 3.9 or newer
- Blender 5.0 or newer, available as `blender` on your `PATH`
- An internet connection for geocoding and map data

Install the Python dependencies in a virtual environment from the repository
root:

```bash
python3 -m venv .venv-topo-mapper
source .venv-topo-mapper/bin/activate
python -m pip install --upgrade pip
python -m pip install geopandas matplotlib numpy osmnx pillow requests shapely
```

## Generate a map

Run the command from `src` so the script can find `render_blender.py`:

```bash
cd src
python generate_map.py \
  --location "Issaquah, WA" \
  --bbox_km 60 \
  --res 2048 \
  --out_dir ../output_map \
  --z_scale 2.5
```

The generated files are written to `output_map/`:

- `heightmap.png` — normalized elevation data used for terrain displacement
- `overlay.png` — transparent roads, waterways, settlements, and peak labels
- `meta.json` — parameters shared with the Blender renderer
- `final_map.png` — rendered map

Run `python generate_map.py --help` from `src` to see the available options.

## Data sources

Elevation is fetched from AWS Open Data Terrarium tiles. Location lookup and
map features use OpenStreetMap through OSMnx. Attribute OpenStreetMap
contributors when sharing generated maps; see
[OpenStreetMap's copyright and license page](https://www.openstreetmap.org/copyright).

## Project layout

```text
src/
  generate_map.py    # Downloads data and creates the overlay
  render_blender.py  # Builds and renders the 3D terrain in Blender
```
