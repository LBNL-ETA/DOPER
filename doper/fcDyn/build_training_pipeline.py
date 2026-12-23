# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Training data pipeline for the fcDyn PV/load forecasting framework.

Assembles a fcDyn-compatible training record from cleaned measurement data
and NOAA HRRR weather forecasts downloaded by HrrrDownloader.

Three-step pipeline:

  Step 1 - Download HRRR weather forecasts (optional; skip if already done).
  Step 2 - Build the master FcDyn training record from measurement CSV + HRRR.
  Step 3 - Generate target-specific training record variants.

Usage (command line):
    python build_training_pipeline.py \\
        --steps 1 2 3 \\
        --measurement-input /path/to/measurements.csv \\
        --hrrr-start 2026-01-01 --hrrr-end 2026-06-30 \\
        --lat 37.87 --lon -122.25 --tz US/Pacific

Usage (Python):
    from doper.fcDyn.build_training_pipeline import run_pipeline, DEFAULT_CONFIG
    import copy

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg['measurement_input_path'] = '/path/to/measurements.csv'
    cfg['hrrr_start_date'] = '2026-01-01'
    cfg['hrrr_end_date'] = '2026-06-30'
    cfg['site_latitude'] = 37.87
    cfg['site_longitude'] = -122.25
    cfg['timezone'] = 'US/Pacific'
    run_pipeline(cfg, steps=[1, 2, 3])

Measurement CSV format (Step 2 input):
    - Column 'Timestamp' (parseable datetime)
    - One or more target columns (e.g. 'pv_total')
    - Column 'dataValid' (bool) marking valid measurements
    - 288 rows per day at 5-min resolution (or any consistent resolution)

HRRR CSV format (Step 2 input, produced by Step 1):
    - Column 'Timestamp' at hourly resolution
    - Feature columns named '{feature}_{lead_hour}' (e.g. 'temp_air_0', 'ghi_3')
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CONFIG: dict = {
    # Site parameters (required for Step 1 / solar position)
    'timezone': 'UTC',
    'site_latitude': None,     # REQUIRED for Step 1 and solar position
    'site_longitude': None,    # REQUIRED for Step 1 and solar position
    'site_altitude': 0.0,

    # Step 1: HRRR download
    'hrrr_start_date': None,   # REQUIRED: 'YYYY-MM-DD'
    'hrrr_end_date': None,     # REQUIRED: 'YYYY-MM-DD'
    'hrrr_output_filename': 'Historic_NOAA_HRRR.csv',
    'hrrr_data_dir': './historic_hrrr',
    'hrrr_max_workers': 4,

    # Step 2: Build master training record
    'measurement_input_path': None,  # REQUIRED: cleaned measurement CSV
    'hrrr_path': None,               # auto-set from hrrr_data_dir/hrrr_output_filename
    'weather_prefixes': [
        'temp_air', 'ghi', 'dni', 'dhi',
        'low_clouds', 'mid_clouds', 'high_clouds', 'total_clouds',
        'wind_speed', 'alt', 'azi', 'zenith', 'airmass', 'ghi_cs', 'dhi_cs'
    ],
    'weather_horizon': 16,
    'pv_columns': ['pv_total'],      # target columns in measurement CSV
    'output_record_path': None,      # auto-set when None

    # Step 3: Target-specific record variants
    'target_records': {
        'total': {
            'target': 'pv_total',
            'drop': [],
            'path': None            # auto-set when None
        }
    },
}

def _resolve_paths(config: dict) -> dict:
    """Derive auto-settable output paths from hrrr_start_date and hrrr_end_date."""
    cfg = copy.deepcopy(config)
    hrrr_dir = Path(cfg['hrrr_data_dir'])
    if cfg['hrrr_path'] is None:
        cfg['hrrr_path'] = str(hrrr_dir / cfg['hrrr_output_filename'])
    if cfg['output_record_path'] is None:
        start = (cfg['hrrr_start_date'] or 'unknown').replace('-', '')
        end = (cfg['hrrr_end_date'] or 'unknown').replace('-', '')
        cfg['output_record_path'] = f'./fcdyn_training_record_{start}_to_{end}.csv'
    for name, trec in cfg['target_records'].items():
        if trec['path'] is None:
            base = Path(cfg['output_record_path']).stem
            trec['path'] = f'./{base}_{name}.csv'
    return cfg

def download_hrrr(config: dict) -> Path:
    """Download historic HRRR forecasts for the configured date range (Step 1).

    Skips download if the output file already exists. The underlying HrrrDownloader
    supports checkpointing, so interrupted downloads can be safely resumed.
    """
    from doper.fcDyn.download_historic_hrrr import HrrrDownloader
    from fmlc.modules.weather_forecast.utils import get_default_config

    wf_cfg = get_default_config()
    wf_cfg['tz'] = config['timezone']
    if config['site_latitude'] is not None:
        wf_cfg['lat'] = config['site_latitude']
    if config['site_longitude'] is not None:
        wf_cfg['lon'] = config['site_longitude']
    wf_cfg['alt'] = config['site_altitude']

    downloader = HrrrDownloader({
        'wf_config': wf_cfg,
        'start_date': config['hrrr_start_date'],
        'end_date': config['hrrr_end_date'],
        'max_workers': config['hrrr_max_workers'],
        'data_dir': config['hrrr_data_dir'],
        'output_filename': config['hrrr_output_filename'],
    })
    out = downloader.output_path
    if out.exists() and out.stat().st_size > 0:
        print(f'Step 1: HRRR file already exists, skipping: {out}')
        return out
    downloader.run()
    print(f'Step 1: HRRR download complete: {out}')
    return out

def build_training_record(config: dict) -> Path:
    """Build the FcDyn training record from measurement CSV + HRRR weather (Step 2).

    Loads the cleaned measurement CSV and the HRRR weather file, reindexes the
    hourly HRRR data to the measurement resolution using forward-fill, inner-joins
    them, and writes a combined CSV. The 'dataValid' column is added if not present.
    """
    pv_columns = config['pv_columns']
    weather_prefixes = config['weather_prefixes']
    horizon = config['weather_horizon']
    weather_columns = [f'{p}_{h}' for p in weather_prefixes for h in range(horizon + 1)]
    output_path = Path(config['output_record_path'])

    if config['measurement_input_path'] is None:
        raise ValueError("measurement_input_path must be set before running Step 2.")

    meas = pd.read_csv(config['measurement_input_path'], parse_dates=['Timestamp'])
    weather = pd.read_csv(config['hrrr_path'], parse_dates=['Timestamp'])
    weather = weather.set_index('Timestamp').sort_index()

    available_weather = [c for c in weather_columns if c in weather.columns]
    missing_weather = [c for c in weather_columns if c not in weather.columns]
    if missing_weather:
        raise ValueError(
            f'HRRR file is missing expected columns: {missing_weather[:10]}...\n'
            f'Available columns (sample): {list(weather.columns[:10])}'
        )

    hrrr_start = weather.index.min()
    meas = meas.loc[meas['Timestamp'] >= hrrr_start].copy()
    if meas.empty:
        raise ValueError(f'No measurement data falls within the HRRR coverage period starting {hrrr_start}.')

    meas_start = meas['Timestamp'].min()
    meas_end = meas['Timestamp'].max()
    weather_reindexed = weather[available_weather].reindex(
        pd.date_range(meas_start, meas_end, freq='5min'), method='ffill'
    )
    weather_reindexed.index.name = 'Timestamp'

    record = meas.set_index('Timestamp').join(weather_reindexed, how='inner')
    if 'dataValid' not in record.columns:
        record['dataValid'] = True

    all_pv = [c for c in pv_columns if c in record.columns]
    other_cols = [c for c in record.columns if c not in all_pv and c != 'dataValid']
    record = record[all_pv + ['dataValid'] + other_cols]
    record = record.sort_index().reset_index()

    if record['Timestamp'].duplicated().any():
        dupes = record.loc[record['Timestamp'].duplicated(), 'Timestamp'].head()
        raise ValueError(f'Duplicate timestamps in output: {dupes.tolist()}')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix('.csv.tmp')
    record.to_csv(tmp, index=False)
    tmp.replace(output_path)

    print('Step 2: Training record built.')
    print(f'  Measurement: {config["measurement_input_path"]}')
    print(f'  HRRR:        {config["hrrr_path"]}')
    print(f'  Output:      {output_path}')
    print(f'  Rows:        {len(record)}')
    print(f'  Range:       {record["Timestamp"].min()} to {record["Timestamp"].max()}')
    return output_path

def generate_target_records(config: dict) -> list:
    """Split the master training record into target-specific variants (Step 3).

    Each variant in config['target_records'] keeps only its designated target
    column and drops the others listed in its 'drop' list.
    """
    input_path = Path(config['output_record_path'])
    source = pd.read_csv(input_path, parse_dates=['Timestamp'])
    output_paths = []
    for name, trec in config['target_records'].items():
        target = trec['target']
        drop = trec['drop']
        out_path = Path(trec['path'])
        output = source.drop(columns=[c for c in drop if c in source.columns])
        if target not in output.columns:
            print(f'WARNING: Target column "{target}" not found for variant "{name}". Skipping.')
            continue
        if output['Timestamp'].duplicated().any():
            raise ValueError(f'Duplicate timestamps in target record "{name}".')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix('.csv.tmp')
        output.to_csv(tmp, index=False)
        tmp.replace(out_path)
        output_paths.append(out_path)
        print(f'Step 3: [{name}] target={target!r} rows={len(output)} -> {out_path.name}')
    return output_paths

def run_pipeline(config: dict, steps: list | None = None) -> None:
    """Run the complete (or partial) training data pipeline.

    Parameters
    ----------
    config:
        Pipeline configuration dict. Start from DEFAULT_CONFIG and update keys.
    steps:
        List of step numbers to run. Defaults to [1, 2, 3].
        Step 1 can be skipped if the HRRR file already exists.
        Steps 2 and 3 depend on the outputs of earlier steps.
    """
    if steps is None:
        steps = [1, 2, 3]
    config = _resolve_paths(config)
    print('=' * 70)
    print(f'FcDyn training pipeline  |  steps: {steps}')
    print('=' * 70)
    if 1 in steps:
        print('\n--- Step 1: Download HRRR ---')
        download_hrrr(config)
    if 2 in steps:
        print('\n--- Step 2: Build training record ---')
        if config.get('measurement_input_path') is None:
            raise ValueError(
                'measurement_input_path is not set. Provide the path to your '
                'cleaned measurement CSV before running Step 2.'
            )
        build_training_record(config)
    if 3 in steps:
        print('\n--- Step 3: Generate target records ---')
        generate_target_records(config)
    print('\n' + '=' * 70)
    print('Pipeline complete.')
    print('=' * 70)

def _load_config(path: str) -> dict:
    """Load a JSON config file and merge with DEFAULT_CONFIG."""
    with open(path) as fh:
        overrides = json.load(fh)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg

def main() -> None:
    """CLI entry point for the fcDyn training pipeline."""
    parser = argparse.ArgumentParser(
        description='FcDyn training data pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--steps', nargs='+', type=int, choices=[1, 2, 3],
                        default=[1, 2, 3], metavar='N',
                        help='Pipeline steps to run (default: 1 2 3)')
    parser.add_argument('--config', metavar='JSON',
                        help='Path to a JSON file with config overrides')
    parser.add_argument('--measurement-input', metavar='CSV',
                        help='Path to cleaned measurement CSV (overrides measurement_input_path)')
    parser.add_argument('--hrrr-start', metavar='DATE',
                        help='HRRR start date YYYY-MM-DD (overrides hrrr_start_date)')
    parser.add_argument('--hrrr-end', metavar='DATE',
                        help='HRRR end date YYYY-MM-DD (overrides hrrr_end_date)')
    parser.add_argument('--lat', type=float, metavar='LAT', help='Site latitude')
    parser.add_argument('--lon', type=float, metavar='LON', help='Site longitude')
    parser.add_argument('--tz', metavar='TZ', help='Site timezone (e.g. US/Pacific)')
    args = parser.parse_args()

    cfg = _load_config(args.config) if args.config else copy.deepcopy(DEFAULT_CONFIG)
    if args.measurement_input:
        cfg['measurement_input_path'] = args.measurement_input
    if args.hrrr_start:
        cfg['hrrr_start_date'] = args.hrrr_start
    if args.hrrr_end:
        cfg['hrrr_end_date'] = args.hrrr_end
    if args.lat is not None:
        cfg['site_latitude'] = args.lat
    if args.lon is not None:
        cfg['site_longitude'] = args.lon
    if args.tz:
        cfg['timezone'] = args.tz
    run_pipeline(cfg, steps=args.steps)

if __name__ == '__main__':
    main()
