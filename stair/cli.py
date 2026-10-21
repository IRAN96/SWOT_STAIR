"""Explicit raw-PIXC inputs; one invocation contains one UTC date."""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xarray as xr

from . import core




def input_manifest(paths, date_str):
    """Validate explicit official product names and preserve input order."""
    seen = set()
    rows = []
    for value in paths:
        path = Path(value).resolve(strict=True)
        if path in seen:
            raise ValueError(f'Duplicate input: {path}')
        seen.add(path)
        match = re.fullmatch(
            r'SWOT_L2_HR_PIXC_\d{3}_\d{3}_\d{3}[LR]_(\d{8})T\d{6}_\d{8}T\d{6}_[^.]+\.nc',
            path.name,
        )
        if match is None or match[1] != date_str.replace('-', ''):
            raise ValueError(f'Expected raw PIXC filename starting on {date_str}: {path.name}')
        if any(row['name'] == path.name for row in rows):
            raise ValueError(f'Duplicate granule filename: {path.name}')
        rows.append({'file_id': len(rows), 'path': str(path), 'name': path.name,
                     'bytes': path.stat().st_size})
    return rows


def correct(manifest, date_str):
    points, segments, summaries = [], [], []
    for row in manifest:
        frame, segmented, summary = core.flatten_points_v7_2(Path(row['path']), row['file_id'])
        if frame.empty:
            raise ValueError(f'No valid correction pixels: {row["path"]}')
        points.append(frame)
        segments.append(segmented)
        summaries.append(summary)
    points = pd.concat(points, ignore_index=True)
    stats = core.build_region_stats(points)
    top = stats.head(core.TOP_N_REGION)
    region, median = core.choose_reference_region(top, date_str)
    fallback = {'reference_region': region, 'reference_median_wse': median,
                'top_regions': top['region'].tolist()}
    references = [core.choose_reference_region_for_file(
        points, int(file_id), date_str, fallback_reference=fallback
    ) for file_id in sorted(points['file_id'].unique())]
    points, corrections = core.apply_region_corrections_per_granule(points, references)
    # Preserve the historical height field; make corrected ellipsoidal height explicit.
    points['height_after'] = (points['height'].to_numpy()
                              + points['dhdp'].to_numpy() * (2 * np.pi * points['best_n'].to_numpy())).astype(np.float32)
    points['longitude'] = points['lon_after']
    points['latitude'] = points['lat_after']
    return points, corrections, pd.concat(segments, ignore_index=True), {
        'fallback_global_date_reference': fallback,
        'granule_reference_rows': references, 'granule_summaries': summaries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', required=True, help='UTC granule start date YYYY-MM-DD')
    parser.add_argument('--input', nargs='+', required=True, type=Path,
                        help='Explicit raw PIXC .nc paths, in historical manifest order if reproducing a run')
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    parser.add_argument('--confirm-inputs', action='store_true',
                        help='Execute only after the printed input list has been confirmed')
    args = parser.parse_args(argv)
    date.fromisoformat(args.date)
    manifest = input_manifest(args.input, args.date)
    print(json.dumps({'date': args.date, 'inputs': manifest, 'bbox': list(core.BBOX)}, indent=2))
    if not args.confirm_inputs:
        print('Inspection only. Confirm these inputs before executing with --confirm-inputs.')
        return
    if args.output.exists():
        parser.error('Output directory already exists; choose a new directory.')
    points, corrections, segments, details = correct(manifest, args.date)
    args.output.mkdir(parents=True, exist_ok=False)
    points.to_pickle(args.output / 'corrected_pixel_cloud.pkl')
    cloud = xr.Dataset.from_dataframe(points.rename_axis('points'))
    cloud['height_before'] = cloud['height'].copy()
    cloud['height'] = cloud['height_after'].copy()
    cloud.attrs.update(algorithm='V7.2',
                       description='Corrected selected PIXC points; original product groups are not reproduced.',
                       wse_formula=core.WSE_FORMULA_LABEL)
    for name in ('height', 'height_before', 'height_after', 'wse_before', 'wse_after'):
        cloud[name].attrs['units'] = 'm'
    cloud.to_netcdf(args.output / 'corrected_pixel_cloud.nc', engine='h5netcdf', group='pixel_cloud')
    corrections.to_csv(args.output / 'region_corrections.csv', index=False)
    segments.to_csv(args.output / 'segmentation.csv', index=False)
    report = {
        'algorithm': 'V7.2', 'date': args.date, 'inputs': manifest,
        'bbox': list(core.BBOX),
        'river_buffer_applied': False, 'external_data': [],
        'point_count': len(points), 'corrected_point_count': int((points['best_n'] != 0).sum()),
        'reference_interval_m': [core.REFERENCE_MEDIAN_MIN, core.REFERENCE_MEDIAN_MAX],
        **details,
    }
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
