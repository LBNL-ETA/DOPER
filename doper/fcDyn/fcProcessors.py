# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Standalone data processor callables for use with training_processor and
inference_processor config keys in ForecasterWrapper.

scaleYByX processors -- scale by a column already present in X:

    config = {
        'training_processor': {'module': 'doper.fcDyn.fcProcessors',
                                'name': 'scaleYByX_training_data'},
        'inference_processor': {'module': 'doper.fcDyn.fcProcessors',
                                 'name': 'unscaleYByX_prediction'},
        'training_processor_config': {'scaleYByX': 'my_column'},
        'inference_processor_config': {'scaleYByX': 'my_column'},
    }

clearsky processors -- scale by pvlib clearsky GHI computed from location.
Requires fmlc.modules.weather_forecast.utils (compute_solar_position) and pvlib.

    config = {
        'training_processor': {'module': 'doper.fcDyn.fcProcessors',
                                'name': 'scaleClearsky_training_data'},
        'inference_processor': {'module': 'doper.fcDyn.fcProcessors',
                                 'name': 'unscaleClearsky_prediction'},
        'training_processor_config': {
            'clearsky_location': {'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific'},
            'clearsky_clip': [0.0, 1.5],
        },
        'inference_processor_config': {
            'clearsky_location': {'lat': 37.87, 'lon': -122.25, 'alt': 50, 'tz': 'US/Pacific'},
            'stepsize': 3600,
        },
    }
"""

import pandas as pd

try:
    from pvlib.location import Location
    _PVLIB_AVAILABLE = True
except ImportError:
    _PVLIB_AVAILABLE = False

try:
    from fmlc.modules.weather_forecast.utils import compute_solar_position
    _SOLPOS_AVAILABLE = True
except ImportError:
    _SOLPOS_AVAILABLE = False

def scaleYByX_training_data(trainingData, config):
    """Scale y by X[scaleYByX] before training; set y=0 where scale==0.

    config['scaleYByX'] may be a column name str or [col, lower_clip, upper_clip].
    """
    scaleYByX = config['scaleYByX']
    if not scaleYByX:
        return trainingData
    if isinstance(scaleYByX, list) and len(scaleYByX) >= 3:
        col, lower, upper = scaleYByX[0], scaleYByX[1], scaleYByX[2]
    elif isinstance(scaleYByX, list):
        col, lower, upper = scaleYByX[0], None, None
    else:
        col, lower, upper = scaleYByX, None, None
    X = trainingData['X']
    y = trainingData['y']
    if col not in X.columns:
        return trainingData
    scale = X[col]
    y_scaled = y.copy()
    nonzero = scale != 0
    y_scaled[nonzero] = y[nonzero] / scale[nonzero]
    y_scaled[~nonzero] = 0
    if lower is not None or upper is not None:
        y_scaled = y_scaled.clip(lower=lower, upper=upper)
    return {'X': X, 'y': y_scaled}

def unscaleYByX_prediction(prediction, X, config):
    """Restore original units by multiplying prediction by X[scaleYByX]."""
    scaleYByX = config['scaleYByX']
    if not scaleYByX:
        return prediction
    col = scaleYByX[0] if isinstance(scaleYByX, list) else scaleYByX
    scale = X[col].values if len(X) > 1 else X[col].iloc[-1]
    if isinstance(prediction, pd.DataFrame):
        return prediction.multiply(scale, axis=0)
    return prediction * scale

def _build_location(config):
    """Instantiate pvlib Location from config['clearsky_location']."""
    if not _PVLIB_AVAILABLE:
        raise ImportError("pvlib is required for clearsky processors. Install with: pip install pvlib")
    loc = config['clearsky_location']
    return Location(loc['lat'], loc['lon'],
                    altitude=loc['alt'] if 'alt' in loc else 0, tz=loc['tz'])

def scaleClearsky_training_data(trainingData, config):
    """Scale y by pvlib clearsky GHI before training; set y=0 at night."""
    if not _SOLPOS_AVAILABLE:
        raise ImportError(
            "fmlc.modules.weather_forecast.utils.compute_solar_position is required. "
            "Ensure fmlc is fully installed."
        )
    location = _build_location(config)
    tz = config['clearsky_location']['tz']
    solar = compute_solar_position(location, trainingData['X'], tz)
    ghi_cs = solar['ghi_cs']
    X = trainingData['X']
    y = trainingData['y']
    y_scaled = y.copy().astype(float)
    nonzero = ghi_cs != 0
    y_scaled[nonzero] = y[nonzero] / ghi_cs[nonzero]
    y_scaled[~nonzero] = 0
    clip = config.get('clearsky_clip', None)
    if clip:
        y_scaled = y_scaled.clip(lower=clip[0], upper=clip[1])
    return {'X': X, 'y': y_scaled}

def unscaleClearsky_prediction(prediction, X, config):
    """Restore original units by multiplying each prediction step by its clearsky GHI."""
    if not _SOLPOS_AVAILABLE:
        raise ImportError(
            "fmlc.modules.weather_forecast.utils.compute_solar_position is required. "
            "Ensure fmlc is fully installed."
        )
    location = _build_location(config)
    tz = config['clearsky_location']['tz']
    stepsize = config['stepsize']
    n_steps = len(prediction)
    if len(X) > 1:
        future_df = pd.DataFrame(index=X.index[:n_steps])
    else:
        future_idx = pd.date_range(
            start=X.index[0] + pd.DateOffset(seconds=stepsize),
            periods=n_steps,
            freq=pd.DateOffset(seconds=stepsize)
        )
        future_df = pd.DataFrame(index=future_idx)
    solar = compute_solar_position(location, future_df, tz)
    ghi_cs = solar['ghi_cs']
    if isinstance(prediction, pd.DataFrame):
        return prediction.multiply(ghi_cs, axis=0)
    return prediction * ghi_cs
