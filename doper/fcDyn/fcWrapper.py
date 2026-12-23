# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
FMLC eFMU wrapper classes for the fcDyn forecaster framework.
"""

import copy
import json
import logging
import pickle
import time
import traceback
import datetime as dtm

import numpy as np
import pandas as pd
import pytz

from fmlc import eFMU
from doper.utility import resolve_wrapper_callable

from . import fcLib
from . import fcSelector
from . import fcDataMgmt

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s (%(name)s:%(funcName)s)',
    datefmt='%Y-%m-%d %H:%M:%S'
)

DEFAULT_CONFIG = {
    'dataX': None,
    'dataY': None,
    'newRecord': {},
    'inputPath': None,
    'csvMetaData': {},
    'columnList': [],
    'scadaColumnList': None,
    'targetName': None,
    'unpackHourly': False,
    'useExternalTrainer': False,
    'isExternalTrainer': False,
    'externalTrainerPath': None,
    'backupData': None,
    'backupPath': None,
    'backupInterval': None,
    'trainingInterval': 60 * 60 * 24 * 7,
    'trainingIntervalBest': 60 * 60 * 24 * 2,
    'trainingIntervalHyper': 60 * 60 * 24 * 7 * 2,
    'trainingHour': 0,
    'predict_last': True,
    'min_score': -1e3,
    'min_samples': 5 * 24,
    'inputProcessed': False,
    'fcParams': {},
    'removeModelsFromPickle': True,
    'replace_seconds': True,
    'training_processor': None,
    'inference_processor': None,
    'training_processor_config': None,
    'inference_processor_config': None,
}

class ForecasterWrapperBase(eFMU):
    """Base class for FMLC eFMU-compatible forecaster wrappers."""

    def __init__(self):
        """Initialize all input/output ports and internal state attributes."""
        self.input = {
            'forecaster-list': None,
            'config': None,
            'weather-data': None,
            'scada-data': None,
            'data-timestamp': None,
            'input-data': None,
            'tz': None,
            'debug': None,
            'timeout': None,
            'last-trainall': None,
            'date-trainall': None,
        }
        self.output = {
            'model-summary': None,
            'output-data': None,
            'quantile-data': None,
            'duration': None,
            'date-trainall': None,
            'last-trainall': None,
        }
        self.init = False
        self.dataManager = None
        self.useExternalTrainer = False
        self.isExternalTrainer = False
        self.csvMetaData = {}
        self.trainingDate = None
        self.trainingDateBest = None
        self.framework = None
        self.bestModel = None
        self.tuned_forecasters = None
        self.retrainDateNext = None
        self.retrainDateLast = None
        self.extDataWritten = False
        self._lastLoadedExt = None
        self.duration = None
        self.fcPrediction = None
        self._lastValidFcPrediction = None
        self.fcPredictionQuantiles = None
        self._lastValidFcPredictionQuantiles = None
        self.debug = None
        self.msg = ''
        self.log = ''
        self.dtFormat = '%Y-%m-%d %H:%M:%S'

    def compute(self):
        """Run the forecaster compute cycle: init, train, predict, output."""
        self._computeSt = time.time()
        self.compute_init()
        if self.valid:
            self.compute_train()
        else:
            return self.msg
        self.manageExternalData()
        if self.valid and self.isExternalTrainer is False:
            self.compute_predict()
        self.compute_output()
        return self.msg

    def compute_init(self):
        """Initialize inputs, data manager, and training data for this compute cycle."""
        self.msg = ''
        self.newPrediction = False
        self.valid = True
        self.extractInputs()
        try:
            self.initData()
            if self.dataManager is not None:
                self.dataManager.updateParams(self.mgmtParams)
                if self._doUpdate:
                    self.updateInputs()
                    self.msg += self.dataManager.msg
        except Exception as e:
            self.msg += f'ERROR: Failed to handle input data.\nError: {e}\n\n{traceback.format_exc()}\n'
            self.valid = False

    def compute_train(self):
        """Train or load forecast models as appropriate for this cycle."""
        if self.useExternalTrainer:
            self.loadExternalModels()
            if self.trainingDate is not None:
                self.retrainDateNext = self.trainingDate + dtm.timedelta(seconds=self.trainingInterval)
                diffHours = self.retrainDateNext.hour - self.trainingHour
                if diffHours < 0:
                    self.retrainDateNext += dtm.timedelta(hours=-diffHours)
                elif diffHours > 0:
                    self.retrainDateNext += dtm.timedelta(hours=24 - diffHours)
            return

        if (self.trainingData['X'] is None) or (self.trainingData['y'] is None):
            self.msg += 'ERROR: Failed to generate training data.\n'
            return

        self.check_training_status()
        if not (self.doRetrainAll or self.doRetrainBest or self.doRetrainHyper):
            return

        self.fcList = (self.tuned_forecasters if self.tuned_forecasters
                       else json.loads(self.input.get('forecaster-list', '[]') or '[]'))

        if self.bestModel is None or self.doRetrainAll or (self.doRetrainBest and not self.isExternalTrainer):
            try:
                fcList = self.fcList
                if self.bestModel and self.doRetrainBest and not self.doRetrainAll:
                    fcList = [fc for fc in self.fcList if fc['name'] == self.bestModel['name']]
                    self.logger.info('evaluating best model')
                else:
                    self.logger.info('evaluating all models')

                trainingData = (self.training_processor(self.trainingData, self.training_processor_config)
                                if self.training_processor is not None else self.trainingData)
                self.framework = fcSelector.ForecasterFramework(
                    params=self.fcParams, data=trainingData, fcList=fcList,
                    debug=self.debug, uid=self.logger_name
                )
                self.framework.evaluateAll()
                self.msg += self.framework.msg
                self.valid = self.valid and self.framework.validData

                if self.valid:
                    if self.framework.best['score_rmse'] > self.minScore:
                        self.bestModel = self.framework.best.to_dict()
                        self.trainingDateBest = self.now
                        if self.doRetrainAll or not self.trainingDate:
                            self.trainingDate = self.now
                        if self.isExternalTrainer:
                            self.logger.info('writing trained models to external file')
                            if self.removeModelsFromPickle:
                                del self.framework.fcData['model']
                                del self.framework.predictions
                                del self.framework.data
                            with open(self.externalTrainerPath, 'wb') as f:
                                pickle.dump(self.framework, f)
                    else:
                        self.valid = False
                        self.msg += (f'WARNING: Training score of {self.framework.best["score_rmse"]}'
                                     f' < {self.minScore}. Invalid training.\n')
                else:
                    self.msg += 'WARNING: Training was not valid.'
            except Exception as e:
                self.msg += f'ERROR: Failed to train forecasters.\nError: {e}\n\n{traceback.format_exc()}\n'

    def tune_hyperparameters(self, method='grid_small', cv=3, n_forecasters=5, n_jobs=1):
        """Run hyperparameter tuning on processed training data.

        Must be called after compute_init(). Results stored in self.tuner and self.tuned_forecasters.
        """
        training_data = (self.training_processor(self.trainingData, self.training_processor_config)
                         if self.training_processor is not None else self.trainingData)
        fw = fcSelector.ForecasterFramework(params=self.fcParams, data=training_data, fcList=[])
        base_forecasters = json.loads(self.input['forecaster-list'])
        self.tuner = fcLib.forecasters(base_forecasters)
        self.tuner.tune_hyperparameters(fw.X, fw.y, method=method, cv=cv,
                                        n_forecasters=n_forecasters, n_jobs=n_jobs)
        self.tuned_forecasters = self.tuner.tuned_forecasters

    def _build_quantile_df(self, model, X):
        """Return a timestamp-indexed DataFrame of quantile predictions for X."""
        q_preds = model.predict_quantile(X)
        first_arr = next(iter(q_preds.values()))
        n_steps = first_arr.shape[1] if first_arr.ndim > 1 else 1
        ts_index = [X.index[0] + pd.DateOffset(seconds=i * self.framework.stepsize)
                    for i in range(n_steps)]
        df = pd.DataFrame(index=ts_index)
        for q, q_arr in q_preds.items():
            df[f'q{q}'] = q_arr[0] if q_arr.ndim > 1 else q_arr
        return df

    def compute_predict(self):
        """Generate a new prediction using the best model and current input data."""
        try:
            is_prob = self.bestModel['is_probabilistic'] if self.bestModel else False
            if (self.inputData is not None) and self.bestModel:
                self.fcPrediction = pd.Series(self.bestModel['model'].predict(self.inputData).tolist())
                self.fcPredictionQuantiles = (self._build_quantile_df(self.bestModel['model'], self.inputData)
                                              if is_prob else None)
                if self.inference_processor is not None:
                    self.fcPrediction = self.inference_processor(
                        self.fcPrediction, self.inputData, self.inference_processor_config)
                    if self.fcPredictionQuantiles is not None:
                        self.fcPredictionQuantiles = self.inference_processor(
                            self.fcPredictionQuantiles, self.inputData, self.inference_processor_config)
                self.newPrediction = True
            elif self.predict_last and self.bestModel:
                X = self.trainingData['X'].iloc[-1:].copy()
                proc_td = (self.training_processor(self.trainingData, self.training_processor_config)
                           if self.training_processor is not None else self.trainingData)
                obs_y = proc_td['y']
                X.loc[X.index, 'obs_y'] = obs_y.reindex(X.index)
                if self.framework.add_observations > 0:
                    X = self.framework.add_historic_observations(
                        X, obs_y, self.framework.add_observations, self.framework.stepsize)
                X = self.framework.add_index_features(X)
                self.fcPrediction = pd.DataFrame(self.bestModel['model'].predict(X)).transpose()
                self.fcPrediction.index = [
                    X.index[0] + pd.DateOffset(seconds=i * self.framework.stepsize)
                    for i in range(len(self.fcPrediction))
                ]
                self.fcPrediction.columns = ['y']
                self.fcPredictionQuantiles = (self._build_quantile_df(self.bestModel['model'], X)
                                              if is_prob else None)
                if self.inference_processor is not None:
                    self.fcPrediction = self.inference_processor(
                        self.fcPrediction, X.iloc[-1:], self.inference_processor_config)
                    if self.fcPredictionQuantiles is not None:
                        self.fcPredictionQuantiles = self.inference_processor(
                            self.fcPredictionQuantiles, X.iloc[-1:], self.inference_processor_config)
                self.newPrediction = True
            elif self.predict_last and not self.bestModel:
                self.msg += 'Waiting to initialize.'
        except Exception as e:
            self.msg += f'ERROR: Failed to generate new prediction: {e}\n\n{traceback.format_exc()}\n'
            self.newPrediction = False

    def compute_output(self):
        """Package results into output dict."""
        self.duration = time.time() - self._computeSt
        if self.bestModel:
            self.output['model-summary'] = {
                'lastTrainedBest': str(self.trainingDateBest),
                'lastTrainedAll': str(self.trainingDate),
                'bestModelName': self.bestModel['name'],
                'bestScore': self.bestModel['score'],
                'bestScoreAdj': self.bestModel['score_adj'],
                'bestScoreMse': self.bestModel['score_mse'],
                'bestScoreRmse': self.bestModel['score_rmse']
            }
        else:
            self.output['model-summary'] = {
                'lastTrainedBest': str(self.trainingDateBest),
                'lastTrainedAll': str(self.trainingDate)
            }
        self.output['valid'] = self.newPrediction
        if self.newPrediction:
            self._lastValidFcPrediction = self.fcPrediction
            self.output['output-data'] = self.fcPrediction.to_json()
            if self.fcPredictionQuantiles is not None:
                self._lastValidFcPredictionQuantiles = self.fcPredictionQuantiles
                self.output['quantile-data'] = self.fcPredictionQuantiles.to_json()
            else:
                self.output['quantile-data'] = None
        elif self._lastValidFcPrediction is not None:
            self.output['output-data'] = self._lastValidFcPrediction.to_json()
            self.output['quantile-data'] = (
                self._lastValidFcPredictionQuantiles.to_json()
                if self._lastValidFcPredictionQuantiles is not None else None
            )
        else:
            self.output['output-data'] = None
            self.output['quantile-data'] = None
        if self.framework is not None and self.debug:
            fcData_filtered = self.framework.fcData[
                [c for c in self.framework.fcData if '-cols' not in c and c != 'model']
            ].copy(deep=True)
            if 'model' in self.framework.fcData.columns:
                fcData_filtered['model'] = self.framework.fcData['model'].apply(str)
            self.output['training-result'] = fcData_filtered.to_json()
        else:
            self.output['training-result'] = None
        if self.useExternalTrainer:
            self.output['date-trainall'] = str(self.retrainDateLast)
        if self.isExternalTrainer:
            self.output['last-trainall'] = (str(self.framework.trainingDate)
                                            if self.framework is not None else None)
        if self.msg == '':
            self.msg = 'Done.'
        self.output['duration'] = self.duration

    def check_training_status(self):
        """Determine which retraining flags to set based on elapsed time and trigger state."""
        self.doRetrainAll = False
        self.doRetrainBest = False
        self.doRetrainHyper = False

        if self.isExternalTrainer:
            if self.retrainDate is None:
                self.msg += 'WARNING: No training date provided. Suspending run.'
                self.valid = False
                return
            self.doRetrainAll = True
            if self.retrainDate > self.now:
                self.doRetrainAll = False
                return
            if self.framework is not None and self.framework.trainingDate is not None:
                if self.retrainDate <= self.framework.trainingDate:
                    self.doRetrainAll = False
                    return
            if self.doRetrainAll:
                self.init = False
                self.dataManager = None
                self.csvMetaData = {}
                self.framework = None
                self.bestModel = None
        else:
            trainingHour = self.now.hour == self.trainingHour
            if self.trainingDate is not None:
                trainingDelta = (self.now - self.trainingDate).total_seconds()
                retrainModels = (trainingDelta >= self.trainingInterval) and trainingHour
            else:
                retrainModels = True
            if self.trainingDateBest is not None:
                trainingDelta = (self.now - self.trainingDateBest).total_seconds()
                retrainBestOnly = (trainingDelta >= self.trainingIntervalBest) and trainingHour
            else:
                retrainBestOnly = False
            self.doRetrainAll = retrainModels
            self.doRetrainBest = retrainBestOnly

    def parseDate(self, var):
        """Parse a datetime string or handle None/-1 inputs; return datetime or None."""
        if isinstance(var, (int, float)):
            var = None
        elif isinstance(var, str) and var == 'None':
            var = None
        if var is not None:
            try:
                var = dtm.datetime.strptime(var.split('.')[0], self.dtFormat)
            except Exception as e:
                self.msg += f'ERROR: Could not parse {var} to datetime: {e}\n'
                var = None
        return var

    def extractInputs(self):
        """Extract and store all input values into instance attributes."""
        self.inputData = self.input.get('input-data', None)
        self.uid = self.input.get('uid', 'root')
        self.logger_name = f'{self.uid}:{__name__}'
        self.logger = logging.getLogger(self.logger_name)
        self.debug = self.input.get('debug', False)
        if self.debug:
            level = {'info': logging.INFO, 'warning': logging.WARNING}.get(self.debug, logging.DEBUG)
            self.logger.setLevel(level)
        else:
            self.logger.setLevel(logging.ERROR)

        self._config = copy.deepcopy(DEFAULT_CONFIG)
        self._config.update(self.input.get('config', {}) or {})
        self.dataValid = None
        self.dataMethod = None
        self.dataX = self._config['dataX']
        self.dataY = self._config['dataY']
        self.inputPath = self._config['inputPath']
        self.csvMetaData = self._config['csvMetaData']
        self.columnList = self._config['columnList']
        self.scadaColumnList = self._config['scadaColumnList']
        self.targetName = self._config['targetName']
        self.unpackHourly = self._config['unpackHourly']
        self.useExternalTrainer = self._config['useExternalTrainer']
        self.isExternalTrainer = self._config['isExternalTrainer']
        self.externalTrainerPath = self._config['externalTrainerPath']
        self.backupData = self._config['backupData']
        self.backupPath = self._config['backupPath']
        self.backupInterval = self._config['backupInterval']
        self.trainingInterval = self._config['trainingInterval']
        self.trainingIntervalBest = self._config['trainingIntervalBest']
        self.trainingIntervalHyper = self._config['trainingIntervalHyper']
        self.trainingHour = self._config['trainingHour']
        self.predict_last = self._config['predict_last']
        self.minScore = self._config['min_score']
        self.minSamples = self._config['min_samples']
        self.removeModelsFromPickle = self._config['removeModelsFromPickle']
        self.training_processor = resolve_wrapper_callable(
            self._config['training_processor'], spec_name='training_processor')
        self.inference_processor = resolve_wrapper_callable(
            self._config['inference_processor'], spec_name='inference_processor')
        self.training_processor_config = self._config['training_processor_config']
        self.inference_processor_config = self._config['inference_processor_config']
        self._lastTrainAll = self.parseDate(self.input.get('last-trainall', None))
        self.retrainDate = self.parseDate(self.input.get('date-trainall', None))
        self.inputProcessed = self._config['inputProcessed']
        self.fcParams = copy.deepcopy(self._config['fcParams'])

        if 'time' in self.input:
            tz = pytz.timezone(self.input.get('tz'))
            self.now = dtm.datetime.fromtimestamp(self.input.get('time'), tz=tz).replace(tzinfo=None)
        else:
            self.logger.warning('using internal clock reference')
            self.now = pd.to_datetime(dtm.datetime.now()).to_pydatetime()
        if self._config['replace_seconds']:
            self.now = self.now.replace(second=0, microsecond=0)
        self.fcParams['now'] = self.now.strftime(self.dtFormat)

        self.mgmtParams = {
            'colList': self.columnList, 'scadaColumnList': self.scadaColumnList,
            'targetColName': self.targetName, 'backupData': self.backupData,
            'backupPath': self.backupPath, 'backupInterval': self.backupInterval,
            'unpackHourly': self.unpackHourly, 'now': self.now, 'csvMetaData': self.csvMetaData
        }
        self.newRecord = self._config['newRecord']
        self.dataScada = self.input.get('scada-data', None)
        self.dataWeather = self.input.get('weather-data', None)
        self.dataTs = self.input.get('data-timestamp', None)
        self._scadaUpdate = not ((self.dataScada in [None, -1]) or (self.dataWeather in [None, -1]))
        self._simpleUpdate = not (self.newRecord in [None, -1, {}])
        self._doUpdate = self._scadaUpdate or self._simpleUpdate

    def initData(self):
        """Initialize training data from inputs; runs only once per instance lifetime."""
        if self.init:
            return
        if self._config == {}:
            return
        if (self.dataX is not None) and (self.dataY is not None):
            self.dataMethod = 'direct'
            self.trainingData = {'X': self.dataX, 'y': self.dataY}
        else:
            self.dataManager = fcDataMgmt.DataManager(
                params=self.mgmtParams, debug=self.debug, uid=self.logger_name)
            if self.inputPath is not None:
                self.dataManager.readRecord(self.inputPath)
                self.dataMethod = 'fromCsv'
            else:
                self.dataMethod = 'initEmpty'
            self.msg += self.dataManager.msg
            self.trainingData = {'X': self.dataManager.X, 'y': self.dataManager.y}
        self.init = True

    def updateInputs(self):
        """Add a new observation row to the training dataset."""
        if self.dataManager is None:
            self.msg += 'ERROR: Cannot add record. Data manager not configured'
            return
        self.dataManager.now = self.now
        if self._scadaUpdate:
            dataTs = self.dataTs if self.dataTs is not None else self.now
            self.dataManager.combineDataRecords(self.dataScada, self.dataWeather, dataTs, writeRecord=True)
            self.trainingData = {'X': self.dataManager.X, 'y': self.dataManager.y}
            self.dataMethod = 'addedRecordCombined'
        elif self._simpleUpdate:
            self.dataManager.addRecord(self.newRecord)
            self.trainingData = {'X': self.dataManager.X, 'y': self.dataManager.y}
            self.dataMethod = 'addedRecordSimple'
        else:
            self.valid = False
            self.msg += 'INFO: Waiting to initialize inputs.'
        if self.dataManager is not None:
            self.dataManager.checkRecordBackup()

    def manageExternalData(self):
        """Write training data to external file when useExternalTrainer is True."""
        if not self.useExternalTrainer:
            return
        nSamples = self.dataManager.dataDf.shape[0]
        if not (nSamples > self.minSamples):
            self.msg += f'INFO: Waiting for enough data {nSamples} < {self.minSamples}\n'
            return
        if self.retrainDateNext is None:
            self.retrainDateNext = self.now
        elif self.retrainDateNext == self.retrainDateLast:
            return
        if self.retrainDateNext <= self.now:
            try:
                self.retrainDateLast = self.retrainDateNext
                self.dataManager.backupData = True
                self.dataManager.saveRecord()
            except Exception as e:
                self.msg += f'ERROR: Could not save training data to external file.\nError: {e}\n\n{traceback.format_exc()}\n'

    def loadExternalModels(self):
        """Load externally trained models from pickle file when available."""
        if not self.useExternalTrainer:
            return
        try:
            if self._lastTrainAll is not None:
                if self._lastTrainAll <= self.now:
                    if self._lastTrainAll != self._lastLoadedExt:
                        self.logger.info('reading trained models from external file')
                        with open(self.externalTrainerPath, 'rb') as fExt:
                            framework = pickle.load(fExt)
                        self.externalTrainer = framework
                        self.framework = self.externalTrainer
                        self.fcList = self.externalTrainer.fcList
                        self.bestModel = self.externalTrainer.best.to_dict()
                        self.trainingDate = self.externalTrainer.trainingDate
                        self._lastLoadedExt = self._lastTrainAll
            elif self.bestModel is None:
                self.valid = False
                self.msg += 'WARNING: Externally trained model not yet available. No prediction generated.'
        except Exception as e:
            self.valid = False
            self.msg += f'ERROR: Failed to open external forecast model\nError: {e}\n\n{traceback.format_exc()}\n'

class ForecasterWrapper(ForecasterWrapperBase):
    """Standard forecaster wrapper: trains internally and generates predictions."""

    def __init__(self):
        """Initialize standard wrapper with internal-trainer input/output schema."""
        ForecasterWrapperBase.__init__(self)
        self.input = {
            'forecaster-list': None,
            'config': None,
            'weather-data': None,
            'scada-data': None,
            'data-timestamp': None,
            'input-data': None,
            'tz': None,
            'debug': None,
            'timeout': None,
            'last-trainall': None,
        }
        self.output = {
            'model-summary': None,
            'output-data': None,
            'quantile-data': None,
            'duration': None,
            'date-trainall': None,
        }

class ForecasterTrainer(ForecasterWrapperBase):
    """External trainer wrapper: receives a retraining trigger and writes models to file."""

    def __init__(self):
        """Initialize trainer wrapper with external-trainer input/output schema."""
        ForecasterWrapperBase.__init__(self)
        self.input = {
            'forecaster-list': None,
            'config': None,
            'tz': None,
            'debug': None,
            'timeout': None,
            'date-trainall': None,
        }
        self.output = {
            'model-summary': None,
            'duration': None,
            'last-trainall': None,
        }
