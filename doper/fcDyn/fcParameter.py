# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Default configuration builder for the fcDyn ForecasterWrapper.
"""

import copy

from .fcWrapper import DEFAULT_CONFIG as default_wrapper
from .fcSelector import DEFAULT_CONFIG as default_selector

# Default SCADA columns matching the DOPER weather forecast output schema.
# Users should update this list to match their measurement system column names.
scadaColumnList = [
    'weather-dhi', 'weather-dni', 'weather-ghi',
    'weather-rhu', 'weather-oat', 'weather-wdi', 'weather-wsp'
]

def default_parameter_forecaster(
    targetName='target', backupPath=None, inputPath=None,
    min_days=14, seed=1, horizon=24, stepsize=60 * 60,
    backupInterval=24 * 60 * 60, trainingInterval=24 * 60 * 60,
    train_method='weekly_split', trainingIntervalBest=24 * 60 * 60,
    trainingIntervalHyper=14 * 24 * 60 * 60, min_score=0, trainingHour=0,
    useExternalTrainer=False, scadaColumnList=copy.deepcopy(scadaColumnList),
    isExternalTrainer=False, externalTrainerPath=None,
    max_workers=1, cv=3, backupData=True, removeModelsFromPickle=True,
    add_observations=0, training_processor=None, inference_processor=None,
    training_processor_config=None, inference_processor_config=None
):
    """Build and return a default ForecasterWrapper configuration dict.

    All paths default to None; set before use. targetName should match the
    column name of the quantity to forecast in the training record CSV.
    """
    if min_days < 7:
        print('WARNING: Need at least 7 days for "min_days".')

    cfg = {
        'inputPath': inputPath,
        'columnList': [],
        'scadaColumnList': scadaColumnList,
        'targetName': targetName,
        'unpackHourly': False,
        'backupData': backupData,
        'backupPath': backupPath,
        'backupInterval': backupInterval,
        'trainingInterval': trainingInterval,
        'trainingIntervalBest': trainingIntervalBest,
        'trainingIntervalHyper': trainingIntervalHyper,
        'trainingHour': trainingHour,
        'predict_last': True,
        'min_score': min_score,
        'inputProcessed': False,
        'removeModelsFromPickle': removeModelsFromPickle,
        'replace_seconds': True,
        'useExternalTrainer': useExternalTrainer,
        'isExternalTrainer': isExternalTrainer,
        'externalTrainerPath': externalTrainerPath,
        'min_samples': min_days * 24 * (60 * 60) / stepsize,
        'training_processor': training_processor,
        'inference_processor': inference_processor,
        'training_processor_config': training_processor_config,
        'inference_processor_config': inference_processor_config,
        'dataX': None,
        'dataY': None,
        'newRecord': {},
        'csvMetaData': {},
        'fcParams': {
            'train_size': 0.75,
            'train_method': train_method,
            'min_days': min_days,
            'horizon': horizon,
            'stepsize': stepsize,
            'add_features': True,
            'seed': seed,
            'max_workers': max_workers,
            'now': None,
            'cv': cv,
            'select_score': {'score': 0, 'score_adj': 1, 'score_time': 0, 'score_cv': 0},
            'add_observations': add_observations
        }
    }

    for k in default_wrapper:
        if k not in cfg:
            print(f'WARNING: Missing key "{k}" in configuration.')
    for k in cfg:
        if k not in default_wrapper:
            print(f'WARNING: Additional key "{k}" in configuration.')
    for k in default_selector:
        if k not in cfg['fcParams']:
            print(f'WARNING: Missing key "{k}" in fcParams configuration.')
    for k in cfg['fcParams']:
        if k not in default_selector:
            print(f'WARNING: Additional key "{k}" in fcParams configuration.')

    return cfg
