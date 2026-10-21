from __future__ import annotations

import argparse

from collections import deque

import json

import math

from pathlib import Path

import time

import numpy as np

import pandas as pd

import scipy.ndimage

from scipy.signal import find_peaks

import xarray as xr

PAD_KM = 5.0

LAT_PAD_DEG = PAD_KM / 111.32

BASE_BBOX = (
    106.57572337101448,
    29.55738927271429,
    111.00475720307692,
    31.06926615681818,
)

LAT_CENTER = (BASE_BBOX[1] + BASE_BBOX[3]) / 2.0

LON_PAD_DEG = PAD_KM / (111.32 * np.cos(np.deg2rad(LAT_CENTER)))

BBOX = (
    BASE_BBOX[0] - LON_PAD_DEG,
    BASE_BBOX[1] - LAT_PAD_DEG,
    BASE_BBOX[2] + LON_PAD_DEG,
    BASE_BBOX[3] + LAT_PAD_DEG,
)

TOP_N_REGION = 20

REFERENCE_MEDIAN_MIN = 140.0

REFERENCE_MEDIAN_MAX = 180.0

CORRECTION_TRIGGER_THRESHOLD_M = 5.0

N_SEARCH_NEIGHBOR_RADIUS = 3

WSE_CORRECTION_VARS = ["geoid", "solid_earth_tide", "load_tide_fes", "pole_tide"]

MIN_REGION_PIXELS_TO_SPLIT = 200

HEIGHT_RANGE_THRESHOLD_M = 20.0

HIST_BIN_WIDTH_M = 2.0

MIN_HIST_BINS = 16

MAX_HIST_BINS = 128

PEAK_MIN_DISTANCE_BINS = 2

PEAK_PROMINENCE_FRAC = 0.05

PEAK_MIN_COUNT_FRAC = 0.03

MAX_PEAK_COUNT = 4

PEAK_HEIGHT_GROW_THRESHOLD_M = 10.0

WSE_FORMULA_LABEL = "height - geoid - solid_earth_tide - load_tide_fes - pole_tide"

QUALITY_AND_CONTEXT_VARS = [
    "classification",
    "water_frac",
    "water_frac_uncert",
    "false_detection_rate",
    "missed_detection_rate",
    "bright_land_flag",
    "layover_impact",
    "sig0",
    "sig0_uncert",
    "phase_noise_std",
    "ancillary_surface_classification_flag",
    "interferogram_qual",
    "classification_qual",
    "geolocation_qual",
    "sig0_qual",
]

REQUIRED_COMPAT_POINT_VARS = [
    "longitude", "latitude", "height", "range_index", "azimuth_index",
    "dheight_dphase", "dlatitude_dphase", "dlongitude_dphase", "geoid",
    "solid_earth_tide", "load_tide_fes", "pole_tide",
]

OPTIONAL_COMPAT_POINT_VARS = [
    "illumination_time", "cross_track", "no_layover_cross_track",
    "pixel_area", "darea_dheight",
]

COMPAT_POINT_VARS = REQUIRED_COMPAT_POINT_VARS + OPTIONAL_COMPAT_POINT_VARS

COMPAT_POINT_DTYPES = {
    "longitude": np.float64,
    "latitude": np.float64,
    "height": np.float32,
    "range_index": np.int32,
    "azimuth_index": np.int32,
    "dheight_dphase": np.float32,
    "dlatitude_dphase": np.float64,
    "dlongitude_dphase": np.float64,
    "geoid": np.float32,
    "solid_earth_tide": np.float32,
    "load_tide_fes": np.float32,
    "pole_tide": np.float32,
    "illumination_time": np.float64,
    "cross_track": np.float32,
    "no_layover_cross_track": np.float32,
    "pixel_area": np.float32,
    "darea_dheight": np.float32,
}

def log(*args):
    print(*args, flush=True)

def elapsed_s(t0: float) -> float:
    return round(time.perf_counter() - t0, 3)

def robust_median(values) -> float:
    arr = np.asarray(values)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.nanmedian(arr))

def open_pixc(path: Path):
    # Preserve PIXC numeric time values and their epoch semantics instead of
    # decoding them to datetime64 and later casting nanoseconds to float.
    return xr.open_dataset(path, group="pixel_cloud", engine="h5netcdf", decode_times=False)

def to_slant_valid(az, rg, values, valid_mask, *, fill_value, dtype):
    az_sel = az[valid_mask]
    rg_sel = rg[valid_mask]
    val_sel = values[valid_mask]

    finite = np.isfinite(az_sel) & np.isfinite(rg_sel) & np.isfinite(val_sel)
    az_sel = az_sel[finite].astype(int)
    rg_sel = rg_sel[finite].astype(int)
    val_sel = val_sel[finite]

    if az_sel.size == 0:
        raise ValueError("No valid points left after filtering.")

    az_min = int(az_sel.min())
    az_max = int(az_sel.max())
    rg_min = int(rg_sel.min())
    rg_max = int(rg_sel.max())
    grid = np.full((az_max - az_min + 1, rg_max - rg_min + 1), fill_value, dtype=dtype)
    grid[az_sel - az_min, rg_sel - rg_min] = val_sel.astype(dtype, copy=False)
    return grid

def build_histogram(values):
    vmin = float(np.nanpercentile(values, 0.0))
    vmax = float(np.nanpercentile(values, 100.0))
    vrange = vmax - vmin
    if not np.isfinite(vrange) or vrange <= 0:
        return None

    nbins = int(math.ceil(vrange / HIST_BIN_WIDTH_M))
    nbins = max(MIN_HIST_BINS, min(MAX_HIST_BINS, nbins))
    counts, edges = np.histogram(values, bins=nbins, range=(vmin, vmax))
    if counts.sum() == 0:
        return None
    centers = 0.5 * (edges[:-1] + edges[1:])
    return counts.astype(np.int32), edges.astype(np.float32), centers.astype(np.float32)

def detect_histogram_peaks(counts):
    if counts is None or len(counts) < 3:
        return np.array([], dtype=int)

    max_count = int(counts.max())
    if max_count <= 0:
        return np.array([], dtype=int)

    prominence = max(1.0, max_count * PEAK_PROMINENCE_FRAC)
    height = max(1.0, max_count * PEAK_MIN_COUNT_FRAC)
    peaks, props = find_peaks(
        counts.astype(np.float64),
        prominence=prominence,
        height=height,
        distance=PEAK_MIN_DISTANCE_BINS,
    )
    if peaks.size == 0:
        return peaks

    order = np.argsort(props["peak_heights"])[::-1]
    peaks = np.sort(peaks[order][:MAX_PEAK_COUNT])
    return peaks.astype(int)

def valley_thresholds_without_filter(counts, edges, peaks) -> list[float]:
    thresholds = []
    for left_peak, right_peak in zip(peaks[:-1], peaks[1:]):
        if right_peak - left_peak <= 1:
            continue
        valley_slice = counts[left_peak : right_peak + 1]
        valley_rel = int(np.argmin(valley_slice))
        valley_idx = left_peak + valley_rel
        thresholds.append(float(edges[valley_idx + 1]))
    return sorted(set(thresholds))

def split_region_into_height_layers_v5(region_heights):
    hist = build_histogram(region_heights)
    if hist is None:
        return None
    counts, edges, centers = hist
    peaks = detect_histogram_peaks(counts)
    if peaks.size == 0:
        return None
    thresholds = valley_thresholds_without_filter(counts, edges, peaks) if peaks.size >= 2 else []
    return {
        "counts": counts,
        "edges": edges,
        "centers": centers,
        "peaks": peaks,
        "thresholds": thresholds,
    }

def choose_peak_seeds(region_mask, height_grid, peak_centers, peak_counts) -> list[dict]:
    coords = np.argwhere(region_mask)
    heights = height_grid[region_mask]
    if len(coords) == 0:
        return []

    centroid = coords.mean(axis=0)
    order = np.argsort(np.asarray(peak_counts))[::-1]
    seeds = []
    used = set()
    for idx in order:
        peak_height = float(peak_centers[idx])
        height_diff = np.abs(heights - peak_height)
        spatial_penalty = np.sum((coords - centroid) ** 2, axis=1)
        rank = np.lexsort((spatial_penalty, height_diff))
        for pos in rank:
            rc = (int(coords[pos, 0]), int(coords[pos, 1]))
            if rc not in used:
                used.add(rc)
                seeds.append(
                    {
                        "row": rc[0],
                        "col": rc[1],
                        "peak_height": peak_height,
                        "peak_count": int(peak_counts[idx]),
                    }
                )
                break
    return seeds

def relabel_sequential(label_grid):
    out = np.zeros(label_grid.shape, dtype=np.int32)
    next_id = 1
    for old_id in np.unique(label_grid[label_grid > 0]):
        out[label_grid == old_id] = next_id
        next_id += 1
    return out

def grow_regions_simultaneously(region_mask, height_grid, seeds):
    assigned = np.zeros(region_mask.shape, dtype=np.int32)
    q = deque()
    peak_heights = {}

    for label_id, seed in enumerate(seeds, start=1):
        r = seed["row"]
        c = seed["col"]
        if assigned[r, c] > 0:
            continue
        assigned[r, c] = label_id
        peak_heights[label_id] = float(seed["peak_height"])
        q.append((r, c, label_id))

    nrows, ncols = assigned.shape
    while q:
        r, c, label_id = q.popleft()
        ref_height = peak_heights[label_id]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr = r + dr
                cc = c + dc
                if rr < 0 or rr >= nrows or cc < 0 or cc >= ncols:
                    continue
                if not region_mask[rr, cc]:
                    continue
                if assigned[rr, cc] > 0:
                    continue
                val = height_grid[rr, cc]
                if not np.isfinite(val):
                    continue
                if abs(float(val) - ref_height) > PEAK_HEIGHT_GROW_THRESHOLD_M:
                    continue
                assigned[rr, cc] = label_id
                q.append((rr, cc, label_id))
    return assigned

def segment_single_region_v5(region_mask, height_grid):
    region_heights = height_grid[region_mask]
    region_size = int(region_mask.sum())
    height_range = float(np.nanmax(region_heights) - np.nanmin(region_heights))
    region_median = robust_median(region_heights)

    if region_size < MIN_REGION_PIXELS_TO_SPLIT:
        return region_mask.astype(np.int32), {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": 1,
            "thresholds": [],
            "split_reason": "skip_small_region",
            "region_median": region_median,
        }

    if not np.isfinite(height_range) or height_range <= HEIGHT_RANGE_THRESHOLD_M:
        return region_mask.astype(np.int32), {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": 1,
            "thresholds": [],
            "split_reason": "skip_small_height_range",
            "region_median": region_median,
        }

    layer_info = split_region_into_height_layers_v5(region_heights)
    if layer_info is None:
        return region_mask.astype(np.int32), {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": 1,
            "thresholds": [],
            "split_reason": "skip_no_multiple_hist_peaks",
            "region_median": region_median,
        }

    peak_centers = [float(layer_info["centers"][i]) for i in layer_info["peaks"]]
    peak_counts = [int(layer_info["counts"][i]) for i in layer_info["peaks"]]
    seeds = choose_peak_seeds(region_mask, height_grid, peak_centers, peak_counts)
    if len(seeds) == 0:
        return region_mask.astype(np.int32), {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": 0,
            "thresholds": [float(x) for x in layer_info["thresholds"]],
            "split_reason": "no_seed_after_peak_pick",
            "region_median": region_median,
        }

    assigned = grow_regions_simultaneously(region_mask, height_grid, seeds)
    assigned = relabel_sequential(assigned)
    assigned_pixels = int(np.count_nonzero(assigned > 0))
    if int(assigned.max()) <= 0 or assigned_pixels == 0:
        return region_mask.astype(np.int32), {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": len(seeds),
            "thresholds": [float(x) for x in layer_info["thresholds"]],
            "split_reason": "empty_after_grow",
            "region_median": region_median,
        }

    if len(seeds) == 1:
        return assigned, {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": len(seeds),
            "thresholds": [float(x) for x in layer_info["thresholds"]],
            "split_reason": "single_peak_seeded_region_grow",
            "region_median": region_median,
        }

    if int(assigned.max()) <= 1:
        return assigned, {
            "region_size": region_size,
            "height_range_m": height_range,
            "peak_count": len(seeds),
            "thresholds": [float(x) for x in layer_info["thresholds"]],
            "split_reason": "single_component_after_grow",
            "region_median": region_median,
        }

    return assigned, {
        "region_size": region_size,
        "height_range_m": height_range,
        "peak_count": len(seeds),
        "thresholds": [float(x) for x in layer_info["thresholds"]],
        "split_reason": "histogram_peaks_seeded_region_grow",
        "region_median": region_median,
    }

def flatten_points_v7_2(path: Path, file_id: int):
    stage_t0 = time.perf_counter()
    log("Processing:", path.name)
    with open_pixc(path) as ds:
        lon = ds["longitude"].values
        lat = ds["latitude"].values
        height = ds["height"].values
        region = ds["phase_unwrapping_region"].values
        az = ds["azimuth_index"].values
        rg = ds["range_index"].values
        dhdp = ds["dheight_dphase"].values
        dlatdp = ds["dlatitude_dphase"].values
        dlondp = ds["dlongitude_dphase"].values
        corr_arrays = {name: ds[name].values for name in WSE_CORRECTION_VARS}
        extra_arrays = {name: ds[name].values for name in QUALITY_AND_CONTEXT_VARS}
        optional_compat_arrays = {
            name: ds[name].values for name in OPTIONAL_COMPAT_POINT_VARS if name in ds
        }
        missing_compat_vars = [name for name in COMPAT_POINT_VARS if name not in ds]
        pixel_shape = lon.shape

    bbox_mask = (
        np.isfinite(lon)
        & np.isfinite(lat)
        & np.isfinite(height)
        & np.isfinite(region)
        & np.isfinite(az)
        & np.isfinite(rg)
        & np.isfinite(dhdp)
        & np.isfinite(dlatdp)
        & np.isfinite(dlondp)
        & (lon >= BBOX[0])
        & (lon <= BBOX[2])
        & (lat >= BBOX[1])
        & (lat <= BBOX[3])
    )
    for arr in corr_arrays.values():
        bbox_mask &= np.isfinite(arr)
    valid_mask = bbox_mask & (region >= 0)

    log("  bbox points:", int(bbox_mask.sum()))
    log("  region=-1 removed:", int((bbox_mask & (region == -1)).sum()))
    log("  valid points used for slant:", int(valid_mask.sum()))

    t0 = time.perf_counter()
    lon_grid = to_slant_valid(az, rg, lon, valid_mask, fill_value=np.nan, dtype=np.float64)
    lat_grid = to_slant_valid(az, rg, lat, valid_mask, fill_value=np.nan, dtype=np.float64)
    height_grid = to_slant_valid(az, rg, height, valid_mask, fill_value=np.nan, dtype=np.float32)
    corr_grids = {
        name: to_slant_valid(az, rg, arr, valid_mask, fill_value=np.nan, dtype=np.float32)
        for name, arr in corr_arrays.items()
    }
    wse_grid = height_grid.copy()
    for grid in corr_grids.values():
        wse_grid = wse_grid - grid
    region_grid = to_slant_valid(az, rg, region, valid_mask, fill_value=-9999, dtype=np.int32)
    az_grid = to_slant_valid(az, rg, az, valid_mask, fill_value=-9999, dtype=np.int32)
    rg_grid = to_slant_valid(az, rg, rg, valid_mask, fill_value=-9999, dtype=np.int32)
    dhdp_grid = to_slant_valid(az, rg, dhdp, valid_mask, fill_value=np.nan, dtype=np.float32)
    dlatdp_grid = to_slant_valid(az, rg, dlatdp, valid_mask, fill_value=np.nan, dtype=np.float64)
    dlondp_grid = to_slant_valid(az, rg, dlondp, valid_mask, fill_value=np.nan, dtype=np.float64)

    extra_grids = {}
    skipped_extra_vars = []
    for name, arr in extra_arrays.items():
        if arr.shape != pixel_shape:
            skipped_extra_vars.append(name)
            continue
        dtype = np.int32 if np.issubdtype(arr.dtype, np.integer) else np.float32
        fill_value = -9999 if np.issubdtype(dtype, np.integer) else np.nan
        extra_grids[name] = to_slant_valid(az, rg, arr, valid_mask, fill_value=fill_value, dtype=dtype)

    optional_compat_grids = {}
    skipped_non_pixel_compat_vars = []
    for name, arr in optional_compat_arrays.items():
        if arr.shape != pixel_shape:
            skipped_non_pixel_compat_vars.append(name)
            continue
        dtype = COMPAT_POINT_DTYPES[name]
        fill_value = -9999 if np.issubdtype(dtype, np.integer) else np.nan
        optional_compat_grids[name] = to_slant_valid(
            az, rg, arr, valid_mask, fill_value=fill_value, dtype=dtype
        )
    slant_elapsed = elapsed_s(t0)

    finite_region = region_grid > -9999
    segmented_region = np.full(region_grid.shape, -9999, dtype=np.int32)
    segment_rows = []
    next_local_region = 1

    t0 = time.perf_counter()
    for original_region in np.unique(region_grid[finite_region]):
        region_mask = region_grid == original_region
        local_labels, meta = segment_single_region_v5(region_mask, wse_grid)
        if local_labels.dtype != np.int32:
            local_labels = local_labels.astype(np.int32)

        for local_id in np.unique(local_labels[local_labels > 0]):
            comp_mask = local_labels == local_id
            comp_wse = wse_grid[comp_mask]
            segmented_region[comp_mask] = next_local_region
            segment_rows.append(
                {
                    "file_name": path.name,
                    "file_id": file_id,
                    "original_region_local": int(original_region),
                    "new_region_local": int(next_local_region),
                    "pixel_count": int(comp_mask.sum()),
                    "original_region_median_wse": meta["region_median"],
                    "component_median_wse": robust_median(comp_wse),
                    "height_range_m": meta["height_range_m"],
                    "peak_count": int(meta["peak_count"]),
                    "thresholds_json": json.dumps(meta["thresholds"]),
                    "split_reason": meta["split_reason"],
                    "is_split_component": int(local_labels.max()) > 1,
                }
            )
            next_local_region += 1
    split_elapsed = elapsed_s(t0)

    point_mask = (
        np.isfinite(lon_grid)
        & np.isfinite(lat_grid)
        & np.isfinite(wse_grid)
        & np.isfinite(dhdp_grid)
        & np.isfinite(dlatdp_grid)
        & np.isfinite(dlondp_grid)
        & (segmented_region > 0)
    )
    new_region_local = segmented_region[point_mask].astype(np.int32, copy=False)
    composite_region = file_id * 100000 + new_region_local
    original_region_local = region_grid[point_mask].astype(np.int32, copy=False)
    original_region = file_id * 100000 + original_region_local

    point_dict = {
        "file_name": np.full(new_region_local.shape, path.name, dtype=object),
        "file_id": np.full(new_region_local.shape, int(file_id), dtype=np.int32),
        "original_region_local": original_region_local,
        "original_region": original_region.astype(np.int32, copy=False),
        "region_local": new_region_local,
        "region": composite_region.astype(np.int32, copy=False),
        "lon_before": lon_grid[point_mask].astype(np.float64, copy=False),
        "lat_before": lat_grid[point_mask].astype(np.float64, copy=False),
        "wse_before": wse_grid[point_mask].astype(np.float32, copy=False),
        "dhdp": dhdp_grid[point_mask].astype(np.float32, copy=False),
        "dlatdp": dlatdp_grid[point_mask].astype(np.float64, copy=False),
        "dlondp": dlondp_grid[point_mask].astype(np.float64, copy=False),
        "longitude": lon_grid[point_mask].astype(np.float64, copy=False),
        "latitude": lat_grid[point_mask].astype(np.float64, copy=False),
        "height": height_grid[point_mask].astype(np.float32, copy=False),
        "range_index": rg_grid[point_mask].astype(np.int32, copy=False),
        "azimuth_index": az_grid[point_mask].astype(np.int32, copy=False),
        "dheight_dphase": dhdp_grid[point_mask].astype(np.float32, copy=False),
        "dlatitude_dphase": dlatdp_grid[point_mask].astype(np.float64, copy=False),
        "dlongitude_dphase": dlondp_grid[point_mask].astype(np.float64, copy=False),
    }
    for name, grid in corr_grids.items():
        point_dict[name] = grid[point_mask].astype(COMPAT_POINT_DTYPES[name], copy=False)
    for name, grid in optional_compat_grids.items():
        point_dict[name] = grid[point_mask].astype(COMPAT_POINT_DTYPES[name], copy=False)
    for name, grid in extra_grids.items():
        values = grid[point_mask]
        if np.issubdtype(grid.dtype, np.integer):
            point_dict[name] = values.astype(np.int32, copy=False)
        else:
            point_dict[name] = values.astype(np.float32, copy=False)

    df = pd.DataFrame(point_dict)
    summary = {
        "file_name": path.name,
        "bbox_points": int(bbox_mask.sum()),
        "region_minus1_removed": int((bbox_mask & (region == -1)).sum()),
        "valid_points_used": int(valid_mask.sum()),
        "slant_point_count": int(point_mask.sum()),
        "slant_elapsed_s": slant_elapsed,
        "region_split_elapsed_s": split_elapsed,
        "flatten_total_s": elapsed_s(stage_t0),
        "saved_extra_vars": sorted(extra_grids.keys()),
        "skipped_non_pixel_vars": skipped_extra_vars,
        "saved_compat_point_vars": [name for name in COMPAT_POINT_VARS if name in point_dict],
        "missing_compat_point_vars": missing_compat_vars,
        "skipped_non_pixel_compat_point_vars": skipped_non_pixel_compat_vars,
    }
    return df, pd.DataFrame(segment_rows), summary

def build_region_stats(point_df: pd.DataFrame) -> pd.DataFrame:
    return (
        point_df.groupby(["region", "region_local", "file_id", "file_name"], as_index=False)
        .agg(
            count=("wse_before", "size"),
            median_wse_before=("wse_before", lambda x: float(np.nanmedian(x))),
        )
        .sort_values(["count", "region"], ascending=[False, True])
        .reset_index(drop=True)
    )

def choose_reference_region(region_stats: pd.DataFrame, date_str: str):
    candidates = region_stats[
        region_stats["median_wse_before"].between(REFERENCE_MEDIAN_MIN, REFERENCE_MEDIAN_MAX, inclusive="both")
    ].copy()
    if candidates.empty:
        raise ValueError(f"No reference region found for {date_str} in top-{TOP_N_REGION} candidate set.")
    row = candidates.sort_values(["count", "region"], ascending=[False, True]).iloc[0]
    return int(row["region"]), float(row["median_wse_before"])

def build_adaptive_n_candidates(group: pd.DataFrame, reference_median: float, median_before: float) -> list[int]:
    median_dhdp = robust_median(group["dhdp"].values)
    if not np.isfinite(median_dhdp) or abs(median_dhdp) < 1e-9:
        return [0]

    n_center = int(np.rint((reference_median - median_before) / (median_dhdp * 2 * np.pi)))
    n_min = n_center - N_SEARCH_NEIGHBOR_RADIUS
    n_max = n_center + N_SEARCH_NEIGHBOR_RADIUS
    candidates = list(range(n_min, n_max + 1))
    if 0 not in candidates:
        candidates.append(0)
    return sorted(set(candidates))

def choose_reference_region_for_file(
    point_df: pd.DataFrame,
    file_id: int,
    date_str: str,
    fallback_reference: dict | None = None,
) -> dict:
    sub = point_df[point_df["file_id"] == file_id].copy()
    if sub.empty:
        raise ValueError(f"No points found for file_id={file_id}")
    region_stats = build_region_stats(sub)
    top_regions = region_stats.head(TOP_N_REGION)["region"].tolist()
    try:
        ref_region, ref_median = choose_reference_region(
            region_stats[region_stats["region"].isin(top_regions)].copy(),
            date_str,
        )
        reference_source = "per_granule"
    except ValueError:
        if fallback_reference is None:
            raise
        ref_region = int(fallback_reference["reference_region"])
        ref_median = float(fallback_reference["reference_median_wse"])
        reference_source = "fallback_global_date"
    return {
        "file_id": int(file_id),
        "file_name": str(sub["file_name"].iloc[0]),
        "reference_region": int(ref_region),
        "reference_median_wse": float(ref_median),
        "top_regions": top_regions,
        "reference_source": reference_source,
    }

def apply_region_corrections_per_granule(point_df: pd.DataFrame, reference_rows: list[dict]):
    point_df = point_df.copy()
    point_df["wse_after"] = point_df["wse_before"].astype(np.float32, copy=True)
    point_df["lat_after"] = point_df["lat_before"].astype(np.float64, copy=True)
    point_df["lon_after"] = point_df["lon_before"].astype(np.float64, copy=True)
    point_df["best_n"] = 0
    ref_df = pd.DataFrame(reference_rows)[["file_id", "reference_region", "reference_median_wse"]].copy()
    point_df = point_df.merge(ref_df, on="file_id", how="left")

    rows = []
    for (region_id, region_local, file_id, file_name), group in point_df.groupby(
        ["region", "region_local", "file_id", "file_name"], sort=False
    ):
        idx = group.index
        reference_median = float(group["reference_median_wse"].iloc[0])
        reference_region = int(group["reference_region"].iloc[0])
        median_before = robust_median(group["wse_before"].values)
        diff_before = median_before - reference_median
        best_n = 0
        best_median = median_before
        best_abs = abs(diff_before)

        if np.isfinite(diff_before) and abs(diff_before) > CORRECTION_TRIGGER_THRESHOLD_M:
            for n in build_adaptive_n_candidates(group, reference_median, median_before):
                test_wse = group["wse_before"].values + group["dhdp"].values * (2 * np.pi * n)
                test_median = robust_median(test_wse)
                test_abs = abs(test_median - reference_median)
                if test_abs < best_abs:
                    best_abs = test_abs
                    best_n = n
                    best_median = test_median

            if best_n != 0:
                phase_shift = 2 * np.pi * best_n
                point_df.loc[idx, "wse_after"] = (
                    group["wse_before"].values + group["dhdp"].values * phase_shift
                ).astype(np.float32)
                point_df.loc[idx, "lat_after"] = (
                    group["lat_before"].values + group["dlatdp"].values * phase_shift
                ).astype(np.float64)
                point_df.loc[idx, "lon_after"] = (
                    group["lon_before"].values + group["dlondp"].values * phase_shift
                ).astype(np.float64)
                point_df.loc[idx, "best_n"] = int(best_n)

        rows.append(
            {
                "region": int(region_id),
                "region_local": int(region_local),
                "file_id": int(file_id),
                "file_name": file_name,
                "count": int(len(group)),
                "median_wse_before": median_before,
                "median_wse_after": best_median if best_n != 0 else median_before,
                "reference_region": reference_region,
                "reference_median_wse": reference_median,
                "best_n": int(best_n),
            }
        )
    return point_df, pd.DataFrame(rows)
