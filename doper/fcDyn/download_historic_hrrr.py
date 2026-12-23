# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Utility to download and process historic NOAA HRRR forecast data for fcDyn training.

Downloads per-hour HRRR forecasts from the NOAA AWS S3 archive, processes them
through pvlib to compute irradiance and solar position, and writes a wide-format
CSV suitable for use with build_training_pipeline.py.

Usage (command line):
    python download_historic_hrrr.py \\
        --start 2026-01-01 --end 2026-01-31 \\
        --lat 37.87 --lon -122.25 --tz US/Pacific \\
        --output-dir ./historic_hrrr

Usage (Python):
    from doper.fcDyn.download_historic_hrrr import HrrrDownloader

    downloader = HrrrDownloader({
        'start_date': '2026-01-01',
        'end_date':   '2026-01-31',
        'wf_config': {
            'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific',
            'horizon': 16, 'add_solpos': True,
            'output_cols': {'temp_air': [-50,50], 'ghi': [0,1000],
                            'dni': [0,1500], 'dhi': [0,1000],
                            'low_clouds': [0,100], 'mid_clouds': [0,100],
                            'high_clouds': [0,100], 'total_clouds': [0,100],
                            'wind_speed': [0,150]},
        },
        'data_dir': './historic_hrrr',
        'output_filename': 'Historic_NOAA_HRRR.csv',
    })
    downloader.run()

The checkpoint file (*.partial.csv) enables resumable downloads.
"""

import argparse
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

try:
    import pygrib
    _PYGRIB_AVAILABLE = True
except ImportError:
    _PYGRIB_AVAILABLE = False

try:
    from pvlib.location import Location
    from fmlc.modules.weather_forecast.resources.pvlib.forecast import HRRR
    from fmlc.modules.weather_forecast.utils import FC_TO_PVLIB_MAP, process_forecast
    _DOPER_WF_AVAILABLE = True
except ImportError:
    _DOPER_WF_AVAILABLE = False

# Map from output column names to HRRR .idx search patterns
_PVLIB_TO_IDX = {
    'Temperature_height_above_ground': ':TMP:2 m above ground:',
    'total_clouds': ':TCDC:entire atmosphere:',
    'low_clouds': ':LCDC:low cloud layer:',
    'mid_clouds': ':MCDC:middle cloud layer:',
    'high_clouds': ':HCDC:high cloud layer:',
    'wind_speed_u': ':UGRD:10 m above ground:',
    'wind_speed_v': ':VGRD:10 m above ground:',
}

DEFAULT_CONFIG = {
    'wf_config': {
        'lat': None,       # REQUIRED: site latitude (degrees)
        'lon': None,       # REQUIRED: site longitude (degrees)
        'alt': 0,          # site altitude (metres)
        'tz': 'UTC',       # local time zone
        'horizon': 16,     # forecast horizon (hours)
        'add_solpos': True,
        'output_cols': {
            'temp_air': [-50, 50],
            'ghi': [0, 1000],
            'dni': [0, 1500],
            'dhi': [0, 1000],
            'low_clouds': [0, 100],
            'mid_clouds': [0, 100],
            'high_clouds': [0, 100],
            'total_clouds': [0, 100],
            'wind_speed': [0, 150]
        }
    },
    'start_date': None,          # REQUIRED: 'YYYY-MM-DD'
    'end_date': None,            # REQUIRED: 'YYYY-MM-DD'
    'forecast_age_hours': 2,
    'max_workers': 4,
    'aws_root': 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com',
    'data_dir': None,            # output directory path; defaults to cwd/historic_hrrr
    'output_filename': 'Historic_NOAA_HRRR.csv',
}

class HrrrDownloader:
    """Downloads and processes historic NOAA HRRR forecast data for a date range."""

    def __init__(self, config=None):
        """Initialize from config dict; merges with DEFAULT_CONFIG."""
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        wf = cfg['wf_config']
        self.latitude = wf['lat']
        self.longitude = wf['lon']
        self.altitude = wf.get('alt', 0)
        self.timezone = wf['tz']
        self.horizon = wf['horizon']
        self.start_date = cfg['start_date']
        self.end_date = cfg['end_date']
        self.forecast_age_hours = cfg['forecast_age_hours']
        self.max_workers = cfg['max_workers']
        self.aws_root = cfg['aws_root']
        data_dir = cfg['data_dir'] or os.path.join(os.getcwd(), 'historic_hrrr')
        self.data_dir = Path(data_dir)
        self.output_path = self.data_dir / cfg['output_filename']
        self.checkpoint_path = self.output_path.with_suffix('.partial.csv')
        self._thread_state = threading.local()
        self._fc_config = {'output_cols': wf['output_cols'], 'add_solpos': wf.get('add_solpos', True)}

        if not _DOPER_WF_AVAILABLE:
            raise ImportError(
                "fmlc.modules.weather_forecast is required. "
                "Ensure fmlc is fully installed."
            )
        if not _PYGRIB_AVAILABLE:
            raise ImportError("pygrib is required. Install with: pip install pygrib")

        self._pvlib_processor = HRRR()
        self._pvlib_processor.location = Location(
            self.latitude, self.longitude, altitude=self.altitude, tz=self.timezone
        )
        self._grib_patterns = {
            grib_col: _PVLIB_TO_IDX[pvlib_col]
            for grib_col, pvlib_col in FC_TO_PVLIB_MAP.items()
            if isinstance(pvlib_col, str) and pvlib_col in _PVLIB_TO_IDX
        }

    def _session(self):
        """Return a per-thread requests session."""
        if not hasattr(self._thread_state, 'session'):
            self._thread_state.session = requests.Session()
        return self._thread_state.session

    def _issue_times(self):
        """Return hourly issue timestamps for the configured date range."""
        return pd.date_range(
            f'{self.start_date} 00:00:00', f'{self.end_date} 23:00:00', freq='1h'
        )

    def _run_initialization_utc(self, issue_time):
        """Convert issue time to the HRRR run UTC initialization time."""
        return (
            issue_time.tz_localize(self.timezone).tz_convert('UTC')
            - pd.Timedelta(hours=self.forecast_age_hours)
        ).tz_localize(None)

    def _object_url(self, run_utc, forecast_hour):
        """Build the S3 URL for a HRRR GRIB2 file."""
        return (f'{self.aws_root}/hrrr.{run_utc:%Y%m%d}/conus/'
                f'hrrr.t{run_utc:%H}z.wrfsfcf{forecast_hour:02}.grib2')

    def _download_with_retry(self, url, headers=None):
        """Download URL content with up to 5 retries using exponential back-off."""
        last_error = None
        for attempt in range(5):
            try:
                response = self._session().get(url, headers=headers, timeout=120)
                response.raise_for_status()
                return response.content
            except Exception as exc:
                last_error = exc
                time.sleep(1 + attempt * 2)
        raise RuntimeError(f'Failed download {url}: {last_error}')

    def _byte_range(self, index_lines, pattern):
        """Return (start, end) byte offsets for a GRIB record matching pattern."""
        for position, line in enumerate(index_lines):
            if pattern not in line:
                continue
            start = int(line.split(':')[1])
            if position + 1 < len(index_lines):
                end = int(index_lines[position + 1].split(':')[1]) - 1
                return start, end
            return start, None
        raise ValueError(f'GRIB record not found: {pattern}')

    def _download_grib_bytes(self, url):
        """Download all required GRIB records for one forecast hour as raw bytes."""
        index_lines = self._download_with_retry(f'{url}.idx').decode().splitlines()
        chunks = {}
        for col_name, idx_pattern in self._grib_patterns.items():
            start, end = self._byte_range(index_lines, idx_pattern)
            range_header = f'bytes={start}-{end}' if end is not None else f'bytes={start}-'
            chunks[col_name] = self._download_with_retry(url, headers={'Range': range_header})
        return chunks

    def _decode_grib_fields(self, chunks):
        """Decode GRIB byte chunks into a dict of field values at the site location."""
        path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.grib2', delete=False) as handle:
                path = handle.name
                for data in chunks.values():
                    handle.write(data)
            grib = pygrib.open(path)
            result = {}
            for message in grib:
                col = str(message).split(':fcst time')[0].split(':', 1)[1]
                if col in self._grib_patterns:
                    values, lats, lons = message.data(
                        lat1=self.latitude - 0.05, lat2=self.latitude + 0.05,
                        lon1=self.longitude - 0.05, lon2=self.longitude + 0.05,
                    )
                    if values.size == 0:
                        raise ValueError(f'No HRRR grid point found near location for {col}.')
                    result[col] = float(values.flat[0])
            grib.close()
            missing = [k for k in self._grib_patterns if k not in result]
            if missing:
                raise ValueError(f'GRIB fields missing: {missing}')
            return result
        finally:
            if path and os.path.exists(path):
                os.remove(path)

    def _download_issue_run(self, issue_time):
        """Download and process all forecast hours for one issue timestamp."""
        run_utc = self._run_initialization_utc(issue_time)
        raw_rows = []
        for lead_hour in range(self.horizon + 1):
            forecast_hour = self.forecast_age_hours + lead_hour
            fields = self._decode_grib_fields(
                self._download_grib_bytes(self._object_url(run_utc, forecast_hour))
            )
            raw_rows.append(fields)
        valid_index = pd.date_range(issue_time, periods=self.horizon + 1, freq='1h')
        raw = pd.DataFrame(raw_rows, index=valid_index)
        processed = process_forecast(raw, self._fc_config, self.timezone, self._pvlib_processor)
        row = {'Timestamp': issue_time}
        for feature in list(self._fc_config['output_cols'].keys()):
            if feature in processed.columns:
                for lead_hour, value in enumerate(processed[feature]):
                    row[f'{feature}_{lead_hour}'] = float(value)
        return row

    def _load_checkpoint(self):
        """Load previously completed rows from the checkpoint file."""
        if not self.checkpoint_path.exists():
            return []
        return pd.read_csv(self.checkpoint_path, parse_dates=['Timestamp']).to_dict('records')

    def _save_checkpoint(self, rows):
        """Persist completed rows to the checkpoint file."""
        frame = pd.DataFrame(rows).drop_duplicates('Timestamp', keep='last')
        frame.sort_values('Timestamp').to_csv(self.checkpoint_path, index=False)

    def run(self):
        """Execute the full download, processing, and save pipeline."""
        if self.start_date is None or self.end_date is None:
            raise ValueError("start_date and end_date must be provided in config.")
        if self.latitude is None or self.longitude is None:
            raise ValueError("wf_config['lat'] and wf_config['lon'] must be provided.")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        rows = self._load_checkpoint()
        completed = {pd.Timestamp(row['Timestamp']) for row in rows}
        pending = [t for t in self._issue_times() if t not in completed]
        print(f'Completed downloads: {len(rows)}')
        print(f'Starting pending downloads: {len(pending)}')
        print(f'Workers: {self.max_workers}')
        failures = []
        t_start = time.time()
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._download_issue_run, t): t for t in pending}
            for number, future in enumerate(as_completed(futures), start=1):
                issue_time = futures[future]
                try:
                    rows.append(future.result())
                except Exception as exc:
                    failures.append((issue_time, str(exc)))
                if number % 10 == 0 or number == len(futures):
                    self._save_checkpoint(rows)
                    elapsed = time.time() - t_start
                    print(f'Processed {number}/{len(pending)}; failures {len(failures)}; '
                          f'elapsed {elapsed:.0f}s', flush=True)
        if failures:
            for issue_time, error in failures[:20]:
                print(issue_time, error)
            raise RuntimeError(f'{len(failures)} issue runs failed. Rerun to retry.')
        frame = pd.DataFrame(rows)
        frame['Timestamp'] = pd.to_datetime(frame['Timestamp'])
        frame = frame.drop_duplicates('Timestamp', keep='last').sort_values('Timestamp').reset_index(drop=True)
        feature_cols = [f'{feat}_{h}' for feat in self._fc_config['output_cols'].keys()
                        for h in range(self.horizon + 1)]
        available = [c for c in feature_cols if c in frame.columns]
        frame[['Timestamp', *available]].to_csv(self.output_path, index=False)
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
        print(f'Saved forecast: {self.output_path}')
        print(f'Total time: {time.time() - t_start:.0f}s')

def main():
    """CLI entry point for the HRRR downloader."""
    parser = argparse.ArgumentParser(description='Download historic NOAA HRRR forecast data.')
    parser.add_argument('--start', required=True, metavar='YYYY-MM-DD', help='Start date')
    parser.add_argument('--end', required=True, metavar='YYYY-MM-DD', help='End date')
    parser.add_argument('--lat', required=True, type=float, help='Site latitude (degrees)')
    parser.add_argument('--lon', required=True, type=float, help='Site longitude (degrees)')
    parser.add_argument('--alt', type=float, default=0, help='Site altitude in metres (default 0)')
    parser.add_argument('--tz', default='UTC', help='Local timezone (default UTC)')
    parser.add_argument('--horizon', type=int, default=16, help='Forecast horizon hours (default 16)')
    parser.add_argument('--forecast-age', type=int, default=2, help='Forecast age hours (default 2)')
    parser.add_argument('--workers', type=int, default=4, help='Parallel download workers (default 4)')
    parser.add_argument('--output-dir', default='./historic_hrrr', help='Output directory')
    parser.add_argument('--output-file', default='Historic_NOAA_HRRR.csv', help='Output filename')
    args = parser.parse_args()

    from fmlc.modules.weather_forecast.utils import get_default_config
    wf_config = get_default_config()
    wf_config['lat'] = args.lat
    wf_config['lon'] = args.lon
    wf_config['alt'] = args.alt
    wf_config['tz'] = args.tz
    wf_config['horizon'] = args.horizon

    HrrrDownloader({
        'wf_config': wf_config,
        'start_date': args.start,
        'end_date': args.end,
        'forecast_age_hours': args.forecast_age,
        'max_workers': args.workers,
        'data_dir': args.output_dir,
        'output_filename': args.output_file,
    }).run()

if __name__ == '__main__':
    main()
