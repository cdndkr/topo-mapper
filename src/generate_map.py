"""
Stage 1: Data Acquisition & Label Overlay Generator
---------------------------------------------------
1. Geocodes a location name -> computes a bounding box of size `bbox_km` x `bbox_km`.
2. Downloads AWS Open Data Terrarium elevation PNG tiles, decodes them to meters,
   and stitches/crops them into a 16-bit grayscale heightmap (`heightmap.png`).
3. Fetches OpenStreetMap roads, rivers, towns, and landmarks via OSMnx and draws
   a pixel-aligned transparent PNG (`overlay.png`) using Web Mercator (EPSG:3857).
4. Launches Blender in headless mode to run `render_blender.py` and produce the
   final shaded-relief map.
"""

import argparse
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import requests
from PIL import Image
from shapely.geometry import box


# ---------------------------------------------------------------------------
# Coordinate & Web Mercator Tile Helpers
# ---------------------------------------------------------------------------
def latlon_to_tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    """Convert WGS84 lat/lon to Web Mercator slippy-map tile indices (x, y)."""
    lat_rad = math.radians(lat)
    n = 2.0 ** z
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def latlon_to_mercator(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS84 lat/lon to EPSG:3857 meters (matches OSMnx projection)."""
    r = 6378137.0
    x = r * math.radians(lon)
    y = r * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))
    return x, y


def pick_zoom_level(bbox_km: float) -> int:
    """Choose a Terrarium tile zoom level balancing detail vs. download size."""
    if bbox_km <= 20:
        return 12
    if bbox_km <= 80:
        return 11
    if bbox_km <= 250:
        return 9
    if bbox_km <= 700:
        return 8
    return 7


# ---------------------------------------------------------------------------
# Step 1: Geocode Location & Build Bounding Box
# ---------------------------------------------------------------------------
def get_bbox(location: str, bbox_km: float) -> tuple[float, float, float, float]:
    """Return (south, west, north, east) centered on `location`."""
    gdf = ox.geocode_to_gdf(location)
    centroid = gdf.geometry.iloc[0].centroid
    center_lat, center_lon = centroid.y, centroid.x

    half_km = bbox_km / 2.0
    # 1 deg latitude ~ 111.32 km; longitude scales by cos(lat)
    d_lat = half_km / 111.32
    d_lon = half_km / (111.32 * math.cos(math.radians(center_lat)))

    return (
        center_lat - d_lat,
        center_lon - d_lon,
        center_lat + d_lat,
        center_lon + d_lon,
    )


# ---------------------------------------------------------------------------
# Step 2: Download & Stitch AWS Terrarium Elevation Tiles
# ---------------------------------------------------------------------------
def fetch_tile(args):
    z, x, y = args
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    img = np.asarray(Image.open(BytesIO(resp.content)).convert("RGB"), dtype=np.float32)
    # Terrarium encoding: height (meters) = (R * 256 + G + B / 256) - 32768
    elev = (img[:, :, 0] * 256.0 + img[:, :, 1] + img[:, :, 2] / 256.0) - 32768.0
    return (x, y, elev)


def build_heightmap(south: float, west: float, north: float, east: float, z: int, out_path: str):
    """Download Terrarium tiles covering bbox and save a 16-bit PNG heightmap."""
    x_min, y_min = latlon_to_tile(north, west, z)
    x_max, y_max = latlon_to_tile(south, east, z)

    tile_coords = [(z, x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]
    print(f"[DEM] Downloading {len(tile_coords)} Terrarium tiles at zoom {z}...")

    nx = x_max - x_min + 1
    ny = y_max - y_min + 1
    canvas = np.zeros((ny * 256, nx * 256), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for x, y, elev in ex.map(fetch_tile, tile_coords):
            col = (x - x_min) * 256
            row = (y - y_min) * 256
            canvas[row : row + 256, col : col + 256] = elev

    # Crop precisely to requested bbox within the stitched tile grid
    def tile_to_px(lat, lon):
        n = 2.0 ** z
        fx = (lon + 180.0) / 360.0 * n - x_min
        lat_rad = math.radians(lat)
        fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n - y_min
        return int(fx * 256), int(fy * 256)

    px_left, px_top = tile_to_px(north, west)
    px_right, px_bottom = tile_to_px(south, east)
    cropped = canvas[
        max(0, px_top) : min(canvas.shape[0], px_bottom),
        max(0, px_left) : min(canvas.shape[1], px_right),
    ]

    min_elev = float(np.nanmin(cropped))
    max_elev = float(np.nanmax(cropped))
    span = max(max_elev - min_elev, 1.0)
    print(f"[DEM] Elevation range: {min_elev:.1f} m to {max_elev:.1f} m")

    # Normalize to 16-bit integer (0..65535) for smooth Blender displacement
    norm = np.clip((cropped - min_elev) / span, 0.0, 1.0)
    height_u16 = (norm * 65535.0).astype(np.uint16)
    Image.fromarray(height_u16, mode="I;16").save(out_path)

    return cropped.shape[1], cropped.shape[0], min_elev, max_elev


# ---------------------------------------------------------------------------
# Step 3: Fetch OSM Vectors & Render Pixel-Aligned Label Overlay
# ---------------------------------------------------------------------------
def build_overlay(south: float, west: float, north: float, east: float,
                  out_path: str, img_size: int = 2048, bbox_km: float = 50.0):
    """Fetch rivers, roads, towns, and landmarks from OSM and render transparent PNG."""
    bbox_tuple = (west, south, east, north)  # OSMnx 2.x order: (left, bottom, right, top)
    merc_left, merc_bottom = latlon_to_mercator(south, west)
    merc_right, merc_top = latlon_to_mercator(north, east)

    fig, ax = plt.subplots(figsize=(img_size / 200, img_size / 200), dpi=200)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.set_xlim(merc_left, merc_right)
    ax.set_ylim(merc_bottom, merc_top)
    ax.axis("off")

    halo = [pe.withStroke(linewidth=3.0, foreground="black", alpha=0.85)]

    # Helper to safely fetch & project OSM layers to EPSG:3857
    def fetch_layer(tags):
        try:
            gdf = ox.features_from_bbox(bbox=bbox_tuple, tags=tags)
            if gdf is not None and len(gdf) > 0:
                return gdf.to_crs(epsg=3857)
        except Exception as e:
            print(f"[OSM] Skipped tags {tags}: {e}")
        return None

    # 1. Rivers & waterways
    water_tags = {"waterway": ["river"]} if bbox_km > 120 else {"waterway": ["river", "stream"]}
    water = fetch_layer(water_tags)
    if water is not None:
        water.plot(ax=ax, color="#3b82f6", linewidth=1.4 if bbox_km > 100 else 1.0, alpha=0.9)

    # 2. Major roads
    road_types = ["motorway", "trunk"] if bbox_km > 120 else ["motorway", "trunk", "primary"]
    roads = fetch_layer({"highway": road_types})
    if roads is not None:
        roads.plot(ax=ax, color="#f59e0b", linewidth=0.9, alpha=0.85)

    # 3. Towns & cities (prioritize larger settlements on wide maps)
    place_types = ["city", "town"] if bbox_km > 100 else ["city", "town", "village"]
    places = fetch_layer({"place": place_types})
    if places is not None and "name" in places.columns:
        places = places.dropna(subset=["name"]).drop_duplicates(subset=["name"])
        for _, row in places.head(35).iterrows():
            pt = row.geometry.centroid
            if merc_left <= pt.x <= merc_right and merc_bottom <= pt.y <= merc_top:
                ax.scatter(pt.x, pt.y, s=22, color="white", edgecolors="black", linewidths=0.8, zorder=5)
                ax.text(pt.x, pt.y + (merc_top - merc_bottom) * 0.012, str(row["name"]),
                        color="white", fontsize=8, fontweight="bold", ha="center",
                        path_effects=halo, zorder=6)

    # 4. Mountain peaks / landmarks
    peaks = fetch_layer({"natural": ["peak"]})
    if peaks is not None and "name" in peaks.columns:
        peaks = peaks.dropna(subset=["name"]).drop_duplicates(subset=["name"])
        for _, row in peaks.head(20).iterrows():
            pt = row.geometry.centroid
            if merc_left <= pt.x <= merc_right and merc_bottom <= pt.y <= merc_top:
                ax.scatter(pt.x, pt.y, marker="^", s=24, color="#fef08a", edgecolors="black", linewidths=0.6, zorder=5)
                ax.text(pt.x, pt.y - (merc_top - merc_bottom) * 0.014, str(row["name"]),
                        color="#fef08a", fontsize=6.5, ha="center",
                        path_effects=halo, zorder=6)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(out_path, dpi=200, transparent=True, pad_inches=0)
    plt.close(fig)
    print(f"[OSM] Saved label overlay -> {out_path}")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate a 3D Blender topographic map with OSM labels.")
    parser.add_argument("--location", type=str, required=True, help="e.g. 'Issaquah, WA' or 'British Columbia'")
    parser.add_argument("--bbox_km", type=float, default=60.0, help="Width/height of bounding box in km")
    parser.add_argument("--res", type=int, default=2048, help="Output image resolution (square pixels)")
    parser.add_argument("--out_dir", type=str, default="output_map", help="Directory for intermediates & final PNG")
    parser.add_argument("--z_scale", type=float, default=2.5, help="Vertical exaggeration in Blender")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    heightmap_path = os.path.abspath(os.path.join(args.out_dir, "heightmap.png"))
    overlay_path = os.path.abspath(os.path.join(args.out_dir, "overlay.png"))
    render_path = os.path.abspath(os.path.join(args.out_dir, "final_map.png"))
    meta_path = os.path.abspath(os.path.join(args.out_dir, "meta.json"))

    print(f"[1/4] Geocoding '{args.location}' ({args.bbox_km} km box)...")
    south, west, north, east = get_bbox(args.location, args.bbox_km)
    z = pick_zoom_level(args.bbox_km)

    print("[2/4] Building 16-bit heightmap...")
    w, h, min_e, max_e = build_heightmap(south, west, north, east, z, heightmap_path)

    print("[3/4] Rendering OSM vector & label overlay...")
    build_overlay(south, west, north, east, overlay_path, img_size=args.res, bbox_km=args.bbox_km)

    meta = {
        "location": args.location,
        "heightmap_path": heightmap_path,
        "overlay_path": overlay_path,
        "render_path": render_path,
        "res": args.res,
        "z_scale": args.z_scale,
        "min_elev": min_e,
        "max_elev": max_e,
        "aspect": w / max(h, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("[4/4] Launching Blender headless render...")
    blender_script = os.path.abspath("render_blender.py")
    cmd = ["blender", "--background", "--python", blender_script, "--", meta_path]
    subprocess.run(cmd, check=True)
    print(f"\nDone! Final map saved to: {render_path}")


if __name__ == "__main__":
    main()