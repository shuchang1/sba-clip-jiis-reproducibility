"""Qualify unmapped-by-the-study NAIP plots using publisher metadata and map labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from fmow_data import digest, json_value, rank, save_json

ROLES = ("support", "selection", "test")


def request(url, **arguments):
    for attempt in range(4):
        try:
            reply = requests.get(url, **arguments)
            reply.raise_for_status()
            return reply
        except requests.RequestException as error:
            if attempt == 3:
                raise OSError(f"Public source {urlsplit(url).hostname} did not return the requested data.") from None
            time.sleep(1.2 * (attempt + 1))


def wcs_metadata(spec, bbox, pixels):
    from rasterio.io import MemoryFile

    params = {"service": "WCS", "version": "1.0.0", "request": "GetCoverage",
              "coverage": spec["wcs_coverage"], "crs": spec["crs"], "response_crs": spec["crs"],
              "format": "GeoTIFF", "time": f'{spec["year"]}-01-01T00:00:00.000Z',
              "bbox": ",".join(map(str, bbox)), "resx": pixels, "resy": pixels}
    for attempt in range(4):
        response = request(spec["wcs_url"], params=params, timeout=spec["catalog_timeout_seconds"])
        if response.content[:2] in (b"II", b"MM"):
            break
        if attempt == 3:
            raise ValueError(f"USGS returned a non-TIFF response for public map extent {bbox}: "
                             f"{response.text[:320]!r}")
        time.sleep(1.2 * (attempt + 1))
    with MemoryFile(response.content) as buffer, buffer.open() as src:
        if str(src.crs) != spec["crs"] or src.count != 1 or src.dtypes[0] != "uint8":
            raise ValueError("USGS land-cover raster uses unexpected units or value encoding.")
        return src.read(1), src.transform, hashlib.sha256(response.content).hexdigest()


def stac_metadata(spec, lon, lat, state):
    import shapely

    d = 0.001
    window = [lon-d, lat-d, lon+d, lat+d]
    year = spec["year"]
    params = {"collections": "naip", "bbox": ",".join(f"{m:.8f}" for m in window),
              "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 20,
              "query": json.dumps({"naip:state": {"eq": state}})}
    response = request(spec["catalog"], params=params, timeout=spec["catalog_timeout_seconds"])
    items = response.json()["features"]
    footprint = shapely.box(*window)
    qualified = []
    for item in items:
        properties = item["properties"]
        if int(properties["naip:year"]) != year or properties["naip:state"] != state:
            raise ValueError("A NAIP asset disagrees with the year or state query.")
        if not shapely.geometry.shape(item["geometry"]).covers(footprint):
            continue
        asset = item["assets"]["image"]["href"]
        uri = urlsplit(asset)
        if (uri.scheme != "https" or not uri.hostname.endswith(".blob.core.windows.net")
                or uri.query or not uri.path.startswith("/naip/")):
            raise ValueError("Unexpected NAIP image URL.")
        qualified.append({"catalog_id": item["id"], "acquired": properties["datetime"],
                          "asset": asset, "gsd": float(properties["gsd"]), "epsg": int(properties["proj:epsg"])})
    return min(qualified, key=lambda r: (r["acquired"], r["catalog_id"])) if qualified else None


def shapefile_in_zip(path):
    import shapefile

    with ZipFile(path) as volume:
        parts = {}
        for extension in ("shp", "dbf", "shx"):
            name, = (n for n in volume.namelist() if n.lower().endswith("." + extension))
            parts[extension] = BytesIO(volume.read(name))
    return shapefile.Reader(**parts)


def projected_geometries(shapes, projection):
    import shapely
    from pyproj import Transformer

    converter = Transformer.from_crs("EPSG:4269", projection, always_xy=True)
    return shapely.transform([shapely.geometry.shape(x.__geo_interface__) for x in shapes],
                             converter.transform, interleaved=False)


def source_pool(run, historical, spec):
    import numpy as np
    from pyproj import Transformer
    import rasterio
    from scipy.spatial import cKDTree
    import shapely

    for name, sha in spec["metadata_sha256"].items():
        if digest(run / name) != sha:
            raise ValueError(f"Metadata acquisition changed for {name}.")
    state_items = json_value(run / "naip-state-2023.json")
    eligible_states = {state for state, data in state_items.items() if data}
    states = [(x.record["STUSPS"].lower(), x.shape)
              for x in shapefile_in_zip(run / "census-state.zip").iterShapeRecords()
              if x.record["STUSPS"].lower() in eligible_states]
    state_shapes = projected_geometries([shape for _, shape in states], spec["crs"])
    urban_shapes = projected_geometries(shapefile_in_zip(run/"census-urban.zip").shapes(), spec["crs"])
    old = []
    hashes = {}
    for role in ROLES:
        source = historical / f"role-{role}.json"
        old += [line["lon_lat"] for line in json_value(source) if line.get("country") == "USA"]
        hashes[role] = digest(source)
    if not old:
        raise ValueError("The prior geographically located U.S. fMoW records are unavailable.")
    historical_xy = Transformer.from_crs("EPSG:4326", spec["crs"], always_xy=True)
    history = cKDTree(np.column_stack(historical_xy.transform(*np.array(old).T)))
    inverse_transform = Transformer.from_crs(spec["crs"], "EPSG:4326", always_xy=True)

    with rasterio.open(run/"nlcd-coarse-2023.tif") as grid:
        if str(grid.crs) != spec["crs"]:
            raise ValueError("Unexpected coarse selection CRS.")
        raster = grid.read(1)
        included = np.isin(raster, [v for codes in spec["classes"].values() for v in codes])
        i, j = np.where(included)
        x, y = rasterio.transform.xy(grid.transform, i, j)
        code = raster[i, j]
    x, y = np.asarray(x), np.asarray(y)
    g, halo = spec["group_m"], spec["halo_m"]
    mx, my = np.mod(x, g), np.mod(y, g)
    keep = (np.minimum(np.minimum(mx, g-mx), np.minimum(my, g-my)) >= halo)
    keep &= history.query(np.column_stack((x, y)))[0] >= spec["historical_fmow_buffer_m"]
    x, y, code = x[keep], y[keep], code[keep]
    points = shapely.points(x, y)
    matches = shapely.STRtree(state_shapes).query(points, predicate="within")
    if len(set(matches[0].tolist())) != len(matches[0]):
        raise ValueError("State polygons are ambiguous for a proposed center.")
    x, y, code = x[matches[0]], y[matches[0]], code[matches[0]]
    near = shapely.STRtree(urban_shapes).query_nearest(shapely.points(x, y),
                                                    max_distance=spec["urban_buffer_m"])
    safe = np.ones(len(x), dtype=bool)
    safe[near[0]] = False
    x, y, code = x[safe], y[safe], code[safe]
    state_codes = np.array([states[i][0] for i in matches[1]])[safe]
    lon, lat = inverse_transform.transform(x, y)
    mapping = {value: name for name, options in spec["classes"].items() for value in options}
    rows = []
    for pos in range(len(x)):
        xx, yy = float(x[pos]), float(y[pos])
        group = f"{int(xx//g)}_{int(yy//g)}"
        tag = f"SBA/NAIP/{spec['year']}/{xx:.3f}/{yy:.3f}"
        rows.append({"source_id": rank(tag), "xy": [xx, yy], "lon_lat": [float(lon[pos]), float(lat[pos])],
                     "state": str(state_codes[pos]), "group": group, "label": mapping[int(code[pos])]})
    return rows, history, hashes, len(old)


def partition(rows, spec):
    """Use the first predetermined hash partition adequate on coarse labels."""
    groups = sorted({r["group"] for r in rows})
    for attempt in range(spec["alternate_partition_limit"]):
        salt = spec["salt"] + f"/{attempt}/"
        identity = {g: int(rank(salt + g)[:16], 16) % 10 for g in groups}
        pools = defaultdict(list)
        for row in rows:
            bucket = identity[row["group"]]
            role = "support" if bucket < 4 else "selection" if bucket < 6 else "test"
            pools[role, row["label"]].append(row)
        if all(len(pools[role, label]) >= spec["targets"][role] for role in ROLES for label in spec["classes"]):
            return attempt, pools
    raise ValueError("The coarse metadata provides no feasible stratified split.")


def ordered_sites(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    levels = sorted(groups, key=lambda key: rank(seed + key))
    for group in levels:
        groups[group].sort(key=lambda row: rank(seed + row["source_id"]), reverse=True)
    while levels:
        for group in levels.copy():
            yield groups[group].pop()
            if not groups[group]:
                levels.remove(group)


def qualify(job):
    run, spec, row = job
    marker = run / "eligibility" / (row["source_id"] + ".json")
    if marker.exists():
        saved = json_value(marker)
        if saved["source"] != row:
            raise ValueError("An eligibility checkpoint has a different sampling center.")
        return saved["qualified"]
    x, y = row["xy"]
    side = spec["raster_label_side"]
    radius = 15 * side
    grid, atlas, sha = wcs_metadata(spec, [x-radius, y-radius, x+radius, y+radius], 30)
    if grid.shape != (side, side) or abs(atlas.c-(x-radius)) > 0.2 or abs(atlas.f-(y+radius)) > 0.2:
        raise ValueError(f"Native reference crop has inconsistent grid geometry: {grid.shape}.")
    selected_codes = spec["classes"][row["label"]]
    good = sum(int(code) in selected_codes for code in grid.ravel())
    match = (good >= spec["raster_label_min_agree"]
             and int(grid[side//2,side//2]) in selected_codes)
    asset = stac_metadata(spec, *row["lon_lat"], row["state"]) if match else None
    qualified = {**row, **asset, "landcover_agreement": good, "native_map_sha256": sha} if asset else None
    save_json(marker, {"source": row, "qualified": qualified, "landcover_agreement": good})
    return qualified


def choose(run, spec, pools, workers):
    selected = {}
    catalog_ids = set()
    with ThreadPoolExecutor(workers) as pool:
        for role in ROLES:
            result = []
            for c in sorted(spec["classes"], key=lambda a: (len(pools[role, a]), a)):
                ranked = ordered_sites(pools[role, c], spec["salt"] + "/" + role + "/" + c + "/")
                count = Counter()
                accepted = 0
                import itertools
                candidates = itertools.islice(ranked, spec["max_qualifications_per_cell"])
                while accepted < spec["targets"][role]:
                    batch = list(itertools.islice(candidates, 2*workers))
                    if not batch:
                        break
                    eligible = pool.map(qualify, ((run, spec, row) for row in batch))
                    for row in eligible:
                        if row is None or row["catalog_id"] in catalog_ids:
                            continue
                        g = row["group"]
                        if count[g] >= spec["group_cap"][role] or accepted == spec["targets"][role]:
                            continue
                        x, y = row["xy"]
                        if any((x-r["xy"][0])**2+(y-r["xy"][1])**2 < spec["min_spacing_m"]**2 for r in result):
                            continue
                        result.append(row)
                        catalog_ids.add(row["catalog_id"])
                        accepted += 1
                        count[g] += 1
                print(f"{role} {c}: {accepted} patches", flush=True)
                if accepted < spec["minimums"][role]:
                    raise ValueError("A source role has fewer eligible map-confirmed patches than required.")
            selected[role] = sorted(result, key=lambda a: a["source_id"])
    return selected


def prepare(args):
    from scipy.spatial import cKDTree

    final = args.run / "naip-role-receipt.json"
    if final.exists():
        raise FileExistsError(final)
    spec = json_value(args.source)
    rows, history, hashes, historic_n = source_pool(args.run, args.historical, spec)
    identity, pools = partition(rows, spec)
    (args.run/"eligibility").mkdir(exist_ok=True)
    chosen = choose(args.run, spec, pools, args.workers)
    if len({r["group"] for r in chosen["test"]}) < spec["minimum_test_blocks"]:
        raise ValueError("The source has insufficient test geography.")
    summaries, role_hashes, minima = {}, {}, {}
    for i, role in enumerate(ROLES):
        part = chosen[role]
        xy = [r["xy"] for r in part]
        index = cKDTree(xy)
        distances = index.query(xy, k=2)[0][:,1]
        if min(distances) < spec["min_spacing_m"]:
            raise ValueError("Within-role minimum separation is violated.")
        minima[role + "/fMoW-US"] = float(min(history.query(xy)[0]))
        for later in ROLES[i+1:]:
            other = chosen[later]
            distance = float(min(index.query([r["xy"] for r in other])[0]))
            if distance < 2*spec["halo_m"] or set(r["group"] for r in part) & set(r["group"] for r in other):
                raise ValueError("Cross-role spatial separation was violated.")
            minima[role+"/"+later] = distance
        marker = args.run / f"role-{role}.json"
        save_json(marker, part)
        role_hashes[role] = digest(marker)
        summaries[role] = {"sites": len(part), "groups": len({r["group"] for r in part}),
                           "classes": dict(Counter(r["label"] for r in part)),
                           "states": len({r["state"] for r in part}),
                           "date_range": [min(r["acquired"][:10] for r in part),
                                          max(r["acquired"][:10] for r in part)]}
    save_json(final, {"source_sha256": digest(args.source), "roles": summaries,
                      "role_sha256": role_hashes, "assignment": identity, "prechecked_candidates": len(rows),
                      "historic_fmow_roles_sha256": hashes, "historic_fmow_us_sites": historic_n,
                      "minimum_projected_separation_m": minima, "scope": "publisher metadata and map values only"})
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "source", "historical"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    prepare(parser.parse_args())
