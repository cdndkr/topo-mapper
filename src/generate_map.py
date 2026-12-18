"""
Stage 1: Data Acquisition & Label Overlay Generator
---------------------------------------------------
GIS & Cartography Architecture:
1. Geocoding (`get_bbox`):
   - Converts a place name into a centroid in WGS84 (EPSG:4326, lat/lon degrees).
   - Expands a square bounding box `(south, west, north, east)` in degrees, scaling
     longitude by cos(latitude) because meridians converge toward the poles.
2. Digital Elevation Model / DEM (`build_heightmap`):
   - Downloads AWS Terrarium slippy-map XYZ PNG tiles (Web Mercator / EPSG:3857).
   - Decodes 24-bit fixed-point RGB values into physical meters.
   - Clamps sea-level & shallow coastal noise (`<= 1.5 m`) to 0 and normalizes ONLY
     land (`> 1.5 m`) into 16-bit unsigned integers (`1..65535`) so deep bathymetry
     never compresses land relief slopes.
3. Vector Overlay (`build_overlay`):
   - Posts the proven, fast single Overpass QL query (`out geom;`) for water `way`s,
     named rivers, major highways, towns, and peaks.
   - Projects WGS84 `(lat, lon)` coordinates into Web Mercator `(x, y meters)` so every
     vector feature aligns pixel-for-pixel with the stitched DEM raster.
4. Headless Render (`main`):
   - Writes `meta.json` and launches Blender Cycles in background mode.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import requests
from PIL import Image

USER_AGENT = "topo-mapper/0.1 (https://github.com/cdndkr/topo-mapper)"
ox.settings.use_cache = True
ox.settings.http_user_agent = USER_AGENT

SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Coordinate & Web Mercator Projection Helpers
# ---------------------------------------------------------------------------
def latlon_to_tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    """
    Convert WGS84 spherical coordinates (lat, lon in degrees) into integer
    slippy-map XYZ tile indices at zoom level `z`.

    GIS Concept:
    - Web Mercator partitions the globe into a 2^z × 2^z grid of 256×256 PNG tiles.
    - X increases eastward (West = 0 -> East = 2^z - 1).
    - Y increases southward (North Pole = 0 -> South Pole = 2^z - 1).
    - `asinh(tan(lat))` matches the conformal projection used by AWS Terrarium and OSM.
    """
    lat_rad = math.radians(lat)
    n = 2.0 ** z
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def latlon_to_mercator(lat: float, lon: float) -> tuple[float, float]:
    """
    Project WGS84 (lat, lon in degrees) into Web Mercator meters (EPSG:3857).

    Why we project vectors instead of plotting raw (lon, lat):
    - At Seattle/Issaquah's latitude (~47.5° N), 1° of longitude is only ~67.6% as wide
      as 1° of latitude. Plotting raw degrees on a Cartesian grid would squash the map
      horizontally and misalign every lake, river, and city label against the DEM raster.
    """
    earth_radius_m = 6378137.0
    x = earth_radius_m * math.radians(lon)
    y = earth_radius_m * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))
    return x, y


def pick_zoom_level(bbox_km: float) -> int:
    """Choose a Terrarium zoom level balancing ground-sample distance vs. tile count."""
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
    """
    Geocode `location` via Nominatim and expand a square box of `bbox_km` around its centroid.
    Returns `(south, west, north, east)` in WGS84 degrees.
    """
    gdf = ox.geocode_to_gdf(location)
    centroid = gdf.geometry.iloc[0].centroid
    center_lat, center_lon = centroid.y, centroid.x

    half_km = bbox_km / 2.0
    # 1° of latitude is nearly constant (~111.32 km everywhere on Earth).
    d_lat = half_km / 111.32
    # 1° of longitude converges toward the poles, scaling by cos(latitude).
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
def fetch_tile(args: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
    """
    Download one 256×256 AWS Terrarium PNG tile and decode RGB into meters.

    Terrarium Encoding:
    - Packs a 24-bit fixed-point elevation value across the three 8-bit channels:
        elevation_m = (R * 256 + G + B / 256) - 32768
    - Gives ~4 mm vertical resolution spanning -32,768 m to +32,767 m.
    """
    z, x, y = args
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()

    img = np.asarray(Image.open(BytesIO(resp.content)).convert("RGB"), dtype=np.float32)
    elev = (img[:, :, 0] * 256.0 + img[:, :, 1] + img[:, :, 2] / 256.0) - 32768.0
    return (x, y, elev)


def build_heightmap(
    south: float, west: float, north: float, east: float, z: int, out_path: str
) -> tuple[int, int, float, float]:
    """
    Download intersecting DEM tiles, stitch them onto a float32 mosaic, crop to the
    exact bounding-box pixel bounds, clamp sea-level noise, normalize land elevation
    to 16-bit grayscale, and write `out_path`.
    """
    # 1. Compute tile index bounds (Y increases southward, so `north` maps to `y_min`).
    x_min, y_min = latlon_to_tile(north, west, z)
    x_max, y_max = latlon_to_tile(south, east, z)

    tile_coords = [
        (z, x, y)
        for x in range(x_min, x_max + 1)
        for y in range(y_min, y_max + 1)
    ]
    print(f"[DEM] Downloading {len(tile_coords)} Terrarium tiles at zoom {z}...", flush=True)

    # 2. Allocate float32 mosaic canvas for the full grid of 256×256 tiles.
    nx = x_max - x_min + 1
    ny = y_max - y_min + 1
    canvas = np.zeros((ny * 256, nx * 256), dtype=np.float32)

    # 3. Fetch tiles concurrently and blit each 256×256 patch into its mosaic slot.
    with ThreadPoolExecutor(max_workers=8) as ex:
        for x, y, elev in ex.map(fetch_tile, tile_coords):
            col = (x - x_min) * 256
            row = (y - y_min) * 256
            canvas[row : row + 256, col : col + 256] = elev

    # 4. Crop mosaic down to exact sub-tile pixel coordinates of (south, west, north, east).
    def tile_to_px(lat: float, lon: float) -> tuple[int, int]:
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

    # 5. Sea-level clamping + land-only 16-bit normalization:
    #    - Why 1.5 m instead of 0.0 m? Terrarium coastal tiles contain tidal flats and
    #      interpolation noise between +0.1 m and +1.5 m inside Puget Sound.
    #    - Why normalize ONLY land pixels? Offshore bathymetry (-3900 m) would otherwise
    #      compress all land elevations into the top 25% of the uint16 range.
    #    - Why 16-bit (uint16)? 8-bit PNG only has 256 steps (causing stair-stepping
    #      terraces on gentle hills); 16-bit gives 65,536 smooth steps.
    raw_min = float(np.nanmin(cropped))
    raw_max = float(np.nanmax(cropped))
    land_mask = cropped > 1.5

    height_u16 = np.zeros_like(cropped, dtype=np.uint16)
    if np.any(land_mask):
        land_min = float(np.nanmin(cropped[land_mask]))
        land_max = float(np.nanmax(cropped[land_mask]))
        span = max(land_max - land_min, 1.0)
        norm_land = np.clip((cropped[land_mask] - land_min) / span, 0.0, 1.0)
        # Reserve pixel value 0 strictly for water; map land across [1..65535].
        height_u16[land_mask] = (1.0 + norm_land * 65534.0).astype(np.uint16)
        min_elev, max_elev = land_min, land_max
    else:
        min_elev, max_elev = 0.0, max(raw_max, 1.0)

    print(
        f"[DEM] Land range: {min_elev:.1f} m to {max_elev:.1f} m "
        f"(raw min: {raw_min:.1f} m; <=1.5 m clamped to 0 for water)",
        flush=True,
    )

    # 6. Save 16-bit single-channel grayscale PNG ('I;16' inferred from uint16 dtype).
    Image.fromarray(height_u16).save(out_path)
    return cropped.shape[1], cropped.shape[0], min_elev, max_elev


# ---------------------------------------------------------------------------
# Step 3: Fetch OSM Vectors & Render Pixel-Aligned Label Overlay
# ---------------------------------------------------------------------------
def query_overpass_cached(ql: str, cache_dir: str = "cache") -> dict:
    """
    Post Overpass QL directly with a compliant User-Agent and local SHA-1 caching.
    Never caches empty responses so transient server timeouts can be retried cleanly.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"overpass_{hashlib.sha1(ql.encode()).hexdigest()}.json")
    if os.path.exists(cache_file):
        print(f"[OSM] Loaded cached Overpass response -> {cache_file}", flush=True)
        with open(cache_file, "r") as f:
            return json.load(f)

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
    ]
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    last_err = None
    for url in endpoints:
        try:
            print(f"[OSM] Querying {url} ...", flush=True)
            resp = requests.post(url, data={"data": ql}, headers=headers, timeout=60)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "json" not in ctype.lower():
                raise ValueError(f"Non-JSON response ({ctype or 'no content-type'})")
            data = resp.json()
            if "remark" in data:
                print(f"[OSM] Overpass remark: {data['remark']}", flush=True)
            if data.get("elements"):
                with open(cache_file, "w") as f:
                    json.dump(data, f)
            return data
        except Exception as e:
            print(f"[OSM] {url} failed ({e})", flush=True)
            last_err = e
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


def build_overlay(
    south: float,
    west: float,
    north: float,
    east: float,
    out_path: str,
    img_size: int = 2048,
    bbox_km: float = 50.0,
    skip_osm: bool = False,
) -> None:
    """
    Render OSM water polygons, rivers, highways, towns, and peaks to a transparent PNG.

    Cartography Concept:
    - Uses `zorder` layering so water sits beneath rivers, rivers beneath highways,
      and labels on top with dark text halos (`patheffects.withStroke`) for readability
      over both bright snow and dark valley shadows.
    """
    merc_left, merc_bottom = latlon_to_mercator(south, west)
    merc_right, merc_top = latlon_to_mercator(north, east)

    fig, ax = plt.subplots(figsize=(img_size / 200, img_size / 200), dpi=200)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.set_xlim(merc_left, merc_right)
    ax.set_ylim(merc_bottom, merc_top)
    ax.axis("off")

    if skip_osm:
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(out_path, dpi=200, transparent=True, pad_inches=0)
        plt.close(fig)
        print(f"[OSM] Skipped Overpass query; saved blank overlay -> {out_path}", flush=True)
        return

    halo = [pe.withStroke(linewidth=3.0, foreground="black", alpha=0.85)]
    place_rx = "city|town" if bbox_km > 100 else "city|town|village"
    bb = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"

    # Single proven Overpass QL query (matches cached fast response).
    # `out geom;` embeds vertex coordinates directly on each way instead of forcing
    # a second recursive node lookup on the server.
    ql = f"""
    [out:json][timeout:55];
    (
      way["natural"="water"]({bb});
      way["waterway"="river"]["name"]({bb});
      way["highway"~"^(motorway|trunk)$"]({bb});
      node["place"~"^({place_rx})$"]["name"]({bb});
      node["natural"="peak"]["name"]({bb});
    );
    out geom;
    """

    try:
        data = query_overpass_cached(ql)
        elements = data.get("elements", [])
    except Exception as e:
        print(f"[OSM] Falling back to blank overlay ({e})", flush=True)
        elements = []

    places = []
    peaks = []

    for el in elements:
        tags = el.get("tags", {})
        el_type = el.get("type")

        if el_type == "way" and "geometry" in el:
            coords = [latlon_to_mercator(pt["lat"], pt["lon"]) for pt in el["geometry"]]
            if len(coords) < 2:
                continue
            xs, ys = zip(*coords)
            if tags.get("natural") == "water" and len(coords) >= 3:
                ax.fill(xs, ys, color="#1d4ed8", alpha=0.90, edgecolor="none", zorder=2)
            elif tags.get("waterway") == "river":
                ax.plot(xs, ys, color="#3b82f6", linewidth=1.3, alpha=0.9, zorder=3)
            elif "highway" in tags:
                ax.plot(xs, ys, color="#f59e0b", linewidth=0.9, alpha=0.85, zorder=4)

        elif el_type == "node" and "name" in tags:
            px, py = latlon_to_mercator(el["lat"], el["lon"])
            if not (merc_left <= px <= merc_right and merc_bottom <= py <= merc_top):
                continue
            if "place" in tags:
                places.append((px, py, tags["name"]))
            elif tags.get("natural") == "peak":
                try:
                    ele = float(str(tags.get("ele", "-1")).split()[0])
                except ValueError:
                    ele = -1.0
                peaks.append((ele, px, py, tags["name"]))

    # Deduplicate and plot towns/cities
    seen_places = set()
    for px, py, name in places:
        if name in seen_places or len(seen_places) >= 35:
            continue
        seen_places.add(name)
        ax.scatter(px, py, s=22, color="white", edgecolors="black", linewidths=0.8, zorder=5)
        ax.text(
            px,
            py + (merc_top - merc_bottom) * 0.012,
            name,
            color="white",
            fontsize=8,
            fontweight="bold",
            ha="center",
            path_effects=halo,
            zorder=6,
        )

    # Sort peaks highest-first so prominent summits win label priority
    peaks.sort(key=lambda item: item[0], reverse=True)
    seen_peaks = set()
    for _, px, py, name in peaks:
        if name in seen_peaks or len(seen_peaks) >= 20:
            continue
        seen_peaks.add(name)
        ax.scatter(px, py, marker="^", s=24, color="#fef08a", edgecolors="black", linewidths=0.6, zorder=5)
        ax.text(
            px,
            py - (merc_top - merc_bottom) * 0.014,
            name,
            color="#fef08a",
            fontsize=6.5,
            ha="center",
            path_effects=halo,
            zorder=6,
        )

    print(
        f"[OSM] Plotted {len(seen_places)} places, {len(seen_peaks)} peaks, and {len(elements)} total features.",
        flush=True,
    )
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(out_path, dpi=200, transparent=True, pad_inches=0)
    plt.close(fig)
    print(f"[OSM] Saved label overlay -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 3D Blender topographic map with OSM labels.")
    parser.add_argument("--location", type=str, required=True, help="e.g. 'Issaquah, WA'")
    parser.add_argument("--bbox_km", type=float, default=60.0, help="Width/height of bounding box in km")
    parser.add_argument("--res", type=int, default=2048, help="Output image resolution (square pixels)")
    parser.add_argument("--out_dir", type=str, default="output_map", help="Directory for intermediates & final PNG")
    parser.add_argument("--z_scale", type=float, default=2.5, help="Vertical exaggeration in Blender")
    parser.add_argument("--skip_osm", action="store_true", help="Skip Overpass label query for fast terrain-only test")
    parser.add_argument(
        "--device",
        type=str,
        default="AUTO",
        choices=["AUTO", "OPTIX", "CUDA", "CPU"],
        help="Blender Cycles render device (default: AUTO tries OPTIX then CPU)",
    )
    parser.add_argument(
        "--blender_bin",
        type=str,
        default=os.environ.get("BLENDER_BIN", "blender"),
        help="Path or command name for Blender executable",
    )
    args = parser.parse_args()

    blender_exe = shutil.which(args.blender_bin)
    if not blender_exe:
        raise FileNotFoundError(f"Could not find Blender executable '{args.blender_bin}'.")

    os.makedirs(args.out_dir, exist_ok=True)
    heightmap_path = os.path.abspath(os.path.join(args.out_dir, "heightmap.png"))
    overlay_path = os.path.abspath(os.path.join(args.out_dir, "overlay.png"))
    render_path = os.path.abspath(os.path.join(args.out_dir, "final_map.png"))
    meta_path = os.path.abspath(os.path.join(args.out_dir, "meta.json"))

    print(f"[1/4] Geocoding '{args.location}' ({args.bbox_km} km box)...", flush=True)
    south, west, north, east = get_bbox(args.location, args.bbox_km)
    z = pick_zoom_level(args.bbox_km)

    print("[2/4] Building 16-bit heightmap...", flush=True)
    w, h, min_e, max_e = build_heightmap(south, west, north, east, z, heightmap_path)

    print("[3/4] Rendering OSM vector & label overlay...", flush=True)
    build_overlay(
        south,
        west,
        north,
        east,
        overlay_path,
        img_size=args.res,
        bbox_km=args.bbox_km,
        skip_osm=args.skip_osm,
    )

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
        "device": args.device,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("[4/4] Launching Blender headless render...", flush=True)
    blender_script = str(SCRIPT_DIR / "render_blender.py")
    cmd = [
        blender_exe,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        blender_script,
        "--",
        meta_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"\nDone! Final map saved to: {render_path}", flush=True)


if __name__ == "__main__":
    main()