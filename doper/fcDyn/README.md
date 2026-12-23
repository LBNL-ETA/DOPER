# fcDyn -- Dynamic Forecaster Selection Module

`doper.fcDyn` is a machine-learning-based multi-horizon forecasting framework
integrated into DOPER. It automatically trains, evaluates, and selects the
best-performing forecaster from a library of scikit-learn and statsmodels models,
updating periodically as new observations arrive.

## Architecture

```
HrrrDownloader                     (download_historic_hrrr.py)
    |
    v
build_training_pipeline.py         (Steps 1-3: assemble training CSV)
    |
    v
DataManager          (fcDataMgmt.py)   -- reads/stores observation records
    |
    v
ForecasterFramework  (fcSelector.py)   -- splits data, trains & evaluates all models
    |
    v
fcLib.py                               -- model library (RF, ExtraTrees, MLP, QRF, ...)
    |
    v
ForecasterWrapper    (fcWrapper.py)    -- FMLC eFMU interface: drives the full loop
```

The `ForecasterWrapper` is an FMLC `eFMU` component that can be dropped into
any FMLC controller stack. On each call to `compute()`, it ingests a new
observation, decides whether retraining is due, selects the best model, and
outputs a multi-step forecast.

## Quick Start

```python
import json
from doper.fcDyn import ForecasterWrapper, default_parameter_forecaster
from doper.fcDyn.fcLib import forecaster_list

wrapper = ForecasterWrapper()

cfg = default_parameter_forecaster(
    targetName='pv_total',
    inputPath='/path/to/training_record.csv',
    horizon=24, stepsize=3600, min_days=14,
    backupPath='/path/to/data_backup.csv'
)
fc_list = [fc for fc in forecaster_list if fc['name'] in ['random_forest', 'multi_layer_perceptron']]

wrapper.input['config'] = cfg
wrapper.input['forecaster-list'] = json.dumps(fc_list)
wrapper.input['time'] = 1750000000.0
wrapper.input['tz'] = 'US/Pacific'

msg = wrapper.compute()
print(wrapper.output['model-summary'])
```

## Building a Training Dataset

### Step 1 -- Download historic HRRR weather forecasts

```python
from doper.fcDyn.download_historic_hrrr import HrrrDownloader

HrrrDownloader({
    'start_date': '2026-01-01',
    'end_date':   '2026-06-30',
    'wf_config': {
        'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific',
        'horizon': 16, 'add_solpos': True,
        'output_cols': {
            'temp_air': [-50, 50], 'ghi': [0, 1000], 'dni': [0, 1500],
            'dhi': [0, 1000], 'low_clouds': [0, 100], 'mid_clouds': [0, 100],
            'high_clouds': [0, 100], 'total_clouds': [0, 100], 'wind_speed': [0, 150]
        },
    },
    'data_dir': './historic_hrrr',
    'output_filename': 'Historic_NOAA_HRRR.csv',
    'max_workers': 6,
}).run()
```

Command line equivalent:

```bash
python -m doper.fcDyn.download_historic_hrrr \
    --start 2026-01-01 --end 2026-06-30 \
    --lat 37.87 --lon -122.25 --tz US/Pacific
```

### Step 2 -- Prepare your measurement CSV

Your CSV must have:
- A `Timestamp` column (parseable datetime, 5-min resolution recommended)
- One or more target columns (e.g. `pv_total` in Watts)
- Optionally a `dataValid` boolean column (added automatically if missing)

### Step 3 -- Build and run the training pipeline

```python
from doper.fcDyn.build_training_pipeline import run_pipeline, DEFAULT_CONFIG
import copy

cfg = copy.deepcopy(DEFAULT_CONFIG)
cfg['measurement_input_path'] = '/path/to/my_measurements.csv'
cfg['hrrr_start_date'] = '2026-01-01'
cfg['hrrr_end_date'] = '2026-06-30'
cfg['site_latitude'] = 37.87
cfg['site_longitude'] = -122.25
cfg['timezone'] = 'US/Pacific'
cfg['pv_columns'] = ['pv_total']

run_pipeline(cfg, steps=[2, 3])  # skip Step 1 if HRRR already downloaded
```

## Available Forecasters

| Name | Algorithm | Probabilistic |
|---|---|---|
| `extra_trees_pipeline` | ExtraTrees + PolynomialFeatures | No |
| `random_forest_pipeline` | RandomForest + PolynomialFeatures + RobustScaler | No |
| `multi_layer_perceptron` | MLPRegressor | No |
| `random_forest` | RandomForestRegressor | No |
| `extra_trees` | ExtraTreesRegressor | No |
| `gradient_boosting` | GradientBoosting (MultiOutput) | No |
| `todt` | Per-hour linear regression vs. OAT | No |
| `quantile_random_forest` | Quantile Regression Forest | Yes |

The `quantile_random_forest` model additionally outputs prediction intervals
via `predict_quantile(X)`, exposed through `wrapper.output['quantile-data']`.

## Data Processors

Processors transform training data before model fitting or scale predictions
after inference. They are configured as module/name references so they remain
JSON-serializable for FMLC stack use.

```python
cfg['training_processor'] = {
    'module': 'doper.fcDyn.fcProcessors',
    'name': 'scaleClearsky_training_data',
}
cfg['inference_processor'] = {
    'module': 'doper.fcDyn.fcProcessors',
    'name': 'unscaleClearsky_prediction',
}
cfg['training_processor_config'] = {
    'clearsky_location': {'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific'},
    'clearsky_clip': [0.0, 1.5],
}
cfg['inference_processor_config'] = {
    'clearsky_location': {'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific'},
    'stepsize': 3600,
}
```

## External Trainer Pattern

For deployment where training is too slow for the real-time loop, use
`ForecasterTrainer` (runs in a separate process or cron job) alongside
`ForecasterWrapper` (configured with `useExternalTrainer=True`):

```python
# Trainer process
trainer_cfg = default_parameter_forecaster(...)
trainer_cfg['isExternalTrainer'] = True
trainer_cfg['externalTrainerPath'] = '/shared/models.pkl'

# Wrapper process
wrapper_cfg = default_parameter_forecaster(...)
wrapper_cfg['useExternalTrainer'] = True
wrapper_cfg['externalTrainerPath'] = '/shared/models.pkl'
```

## Dependencies

| Package | Required | Purpose |
|---|---|---|
| `scikit-learn` | Yes | ML model library |
| `statsmodels` | Yes | SARIMAX model |
| `scipy` | Yes | Hyperparameter search distributions |
| `fmlc` | Yes | eFMU base class |
| `pvlib` | Yes (clearsky processors) | Solar position and clear-sky irradiance |
| `pygrib` | Optional | HRRR GRIB2 file decoding (Step 1 only) |
| `requests` | Optional | HRRR download (Step 1 only) |

Install optional dependencies for the downloader:

```bash
pip install pygrib requests
```

