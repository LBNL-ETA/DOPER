# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Unit tests for the doper.fcDyn module.
"""

import numpy as np
import pandas as pd
import pytest


def _make_synthetic_data(n_days=20, stepsize=3600, horizon_hours=4):
    """Build a minimal synthetic training dataset for fcDyn tests."""
    n_steps = n_days * 24
    idx = pd.date_range('2026-01-01', periods=n_steps, freq=f'{stepsize//60}min')
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        'temp_air_0': rng.normal(15, 5, n_steps),
        'ghi_0': rng.uniform(0, 800, n_steps),
        'dataValid': True
    }, index=idx)
    y = pd.Series(rng.uniform(0, 10, n_steps), index=idx, name='pv_total')
    return {'X': X, 'y': y}


def test_import():
    """Verify that the fcDyn public API imports cleanly."""
    from doper.fcDyn import (
        forecasters, forecaster_list,
        ForecasterFramework,
        ForecasterWrapper, ForecasterTrainer,
        DataManager,
        default_parameter_forecaster
    )
    assert callable(default_parameter_forecaster)
    assert isinstance(forecaster_list, list)
    assert len(forecaster_list) > 0


def test_default_parameter():
    """Verify default_parameter_forecaster returns a well-structured config dict."""
    from doper.fcDyn import default_parameter_forecaster
    cfg = default_parameter_forecaster(targetName='pv_total')
    assert isinstance(cfg, dict)
    assert 'fcParams' in cfg
    assert cfg['targetName'] == 'pv_total'
    assert 'horizon' in cfg['fcParams']
    assert 'stepsize' in cfg['fcParams']
    assert cfg['fcParams']['horizon'] == 24
    assert cfg['fcParams']['stepsize'] == 3600


def test_forecaster_library_randomforest():
    """Fit a randomforest model on synthetic data and check predict/score work."""
    from doper.fcDyn.fcLib import randomforest
    rng = np.random.default_rng(0)
    n = 50
    X = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n)})
    y = pd.DataFrame({'y_0': rng.normal(size=n), 'y_1': rng.normal(size=n)})
    model = randomforest({})
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape[0] == n
    score = model.score(X, y)
    assert isinstance(float(score), float)


def test_forecaster_library_qrf():
    """Fit a QRF model and verify predict_quantile returns expected structure."""
    from doper.fcDyn.fcLib import quantileregressionforest
    rng = np.random.default_rng(1)
    n = 60
    X = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n)})
    y = pd.DataFrame({'y_0': rng.normal(size=n)})
    param = {'n_estimators': 10, 'quantiles': [0.1, 0.5, 0.9]}
    model = quantileregressionforest(param)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape[0] == n
    q_preds = model.predict_quantile(X)
    assert 0.1 in q_preds and 0.5 in q_preds and 0.9 in q_preds
    assert q_preds[0.5].shape[0] == n


def test_forecaster_framework_init():
    """Verify ForecasterFramework initializes correctly with valid data."""
    from doper.fcDyn import ForecasterFramework
    data = _make_synthetic_data(n_days=20)
    fw = ForecasterFramework(
        params={'horizon': 4, 'stepsize': 3600, 'min_days': 5, 'add_features': True},
        data=data,
        fcList=[]
    )
    assert fw.X is not None
    assert fw.y is not None
    assert fw.validData is True


def test_forecaster_framework_evaluate():
    """Verify ForecasterFramework.evaluate returns a valid results dict."""
    from doper.fcDyn import ForecasterFramework
    from doper.fcDyn.fcLib import randomforest
    data = _make_synthetic_data(n_days=25)
    fw = ForecasterFramework(
        params={'horizon': 2, 'stepsize': 3600, 'min_days': 5},
        data=data,
        fcList=[]
    )
    assert fw.X is not None
    n = len(fw.X)
    split = int(n * 0.75)
    X_train, X_test = fw.X.iloc[:split], fw.X.iloc[split:]
    y_train, y_test = fw.y.iloc[:split], fw.y.iloc[split:]
    model = randomforest({})
    result = fw.evaluate(model, X_train=X_train, X_test=X_test,
                         y_train=y_train, y_test=y_test, cv=2)
    assert result['valid'] == 1
    assert 'score' in result
    assert isinstance(result['score'], float)


def test_data_manager_init():
    """Verify DataManager initializes with an empty record when no data is provided."""
    from doper.fcDyn import DataManager
    dm = DataManager(params={
        'colList': [],
        'targetColName': 'pv_total',
        'backupData': False
    })
    assert dm.X is None
    assert dm.y is None
