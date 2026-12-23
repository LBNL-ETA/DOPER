# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Forecaster framework for training, evaluating, and selecting ML models.
"""

import os
import copy
import time
import json
import logging
import traceback
import concurrent.futures

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error

from . import fcLib

DEFAULT_CONFIG = {
    'train_size': 0.75,
    'train_method': 'train_test_split',
    'min_days': 5,
    'horizon': 24,
    'stepsize': 60 * 60,
    'seed': int(time.time()),
    'max_workers': None,
    'add_features': True,
    'now': None,
    'cv': 5,
    'select_score': {'score': 0, 'score_adj': 1, 'score_time': 0, 'score_cv': 0},
    'add_observations': 0
}

def adjust_r2(r2, n, p):
    """Return adjusted R2; falls back to plain R2 when sample count is too small."""
    denom = n - p - 1
    if denom <= 0:
        return r2
    return 1 - (1 - r2) * (n - 1) / denom

class ForecasterFramework():
    """Framework for defining, training, evaluating, and selecting forecaster models."""

    def __init__(self, params={}, data=None, fcList=[], debug=False, uid='root'):
        """Initialize with model list and optional training data dict {'X': df, 'y': series}."""
        self.params = copy.deepcopy(DEFAULT_CONFIG)
        self.params.update(params)
        self.fcList = fcList
        self.debug = debug
        self.uid = uid
        self.fcData = None
        self.bestModel = None
        self.bestScore = None
        self.bestModelName = None
        self.trainingDate = None
        self.logger_name = f'{uid}:{__name__}'
        self.logger = logging.getLogger(self.logger_name)
        if self.debug:
            if self.debug == 'info':
                self.logger.setLevel(logging.INFO)
            elif self.debug == 'warning':
                self.logger.setLevel(logging.WARNING)
            else:
                self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.ERROR)
        self.msg = ''
        self.dtFormat = '%Y-%m-%d %H:%M:%S'
        self.train_size = self.params['train_size']
        self.train_method = self.params['train_method']
        self.min_days = self.params['min_days']
        self.horizon = self.params['horizon']
        self.stepsize = self.params['stepsize']
        self.seed = self.params['seed']
        self.cv = self.params['cv']
        self.select_score = self.params['select_score']
        self.max_workers = (os.cpu_count() - 2 if not self.params['max_workers']
                            else int(self.params['max_workers']))
        self.addFeatures = bool(self.params['add_features'])
        self.add_observations = int(self.params['add_observations'])
        if self.params['now']:
            self.now = datetime.strptime(self.params['now'], self.dtFormat)
        else:
            self.now = datetime.now()
        if data:
            self.updateData(data)
        else:
            self.initRecord()

    def initRecord(self):
        """Initialize empty data attributes when no data is provided."""
        self.X = None
        self.y = None
        self.validData = False

    def validateData(self, add_days=0):
        """Validate that training data has sufficient time span."""
        try:
            data = self.data
            assert len(data['X']) == len(data['y']), "Length of data differs."
            if data['X'].index[0] + pd.DateOffset(days=self.min_days + add_days) > data['X'].index[-1]:
                self.logger.warning('Data horizon is too short.')
                self.msg += 'WARNING: Data horizon is too short.\n'
                self.validData = False
            else:
                self.validData = True
        except Exception as e:
            self.msg += f'WARNING: Data validation failed: {e}\n\n{traceback.format_exc()}\n'
            self.validData = False

    def add_index_features(self, X):
        """Add calendar-derived feature columns (dayofweek, hourofday, etc.) to X."""
        X['dayofweek'] = X.index.dayofweek
        X['hourofday'] = X.index.hour
        X['minuteofhour'] = X.index.minute
        X['daytype'] = X['dayofweek'].apply(lambda x: 0 if x < 5 else 1)
        return X

    def add_historic_observations(self, X, y, add_observations, stepsize):
        """Add lagged target values as feature columns obs_y_{-1} ... obs_y_{-N} to X."""
        obs_hist = {
            f'obs_y_{-(h+1)}': y.reindex(X.index - pd.DateOffset(seconds=stepsize * (h + 1))).values
            for h in range(add_observations)
        }
        return pd.concat([X, pd.DataFrame(obs_hist, index=X.index)], axis=1)

    def make_samples(self, data, horizon=24, stepsize=3600, addFeatures=False, add_observations=0):
        """Reshape data into multi-step forecast samples (X features, y multi-column targets)."""
        X = data['X'].copy(deep=True)
        horizon_tot = int(horizon * 3600 / stepsize)
        y_cols = [f'y_{h}' for h in range(horizon_tot)]
        y = data['y'].sort_index()
        X['obs_y'] = y.reindex(X.index)
        targets = {
            col: y.reindex(X.index + pd.DateOffset(seconds=stepsize * (h + 1))).values
            for h, col in enumerate(y_cols)
        }
        X = pd.concat([X, pd.DataFrame(targets, index=X.index)], axis=1)
        if add_observations > 0:
            X = self.add_historic_observations(X, y, add_observations, stepsize)
        if addFeatures:
            X = self.add_index_features(X)
        X = X.dropna()
        return {'X': X[[c for c in X.columns if c not in y_cols]], 'y': X[y_cols]}

    def updateData(self, data):
        """Replace training data and re-validate."""
        self.data = data
        self.X = None
        self.y = None
        self.validateData(add_days=1)
        if self.validData:
            self.data = self.make_samples(self.data, horizon=self.horizon,
                                          stepsize=self.stepsize, addFeatures=self.addFeatures,
                                          add_observations=self.add_observations)
            self.validateData()
            if self.validData:
                self.X = self.data['X']
                self.y = self.data['y']

    def updateForecasters(self, fcList):
        """Replace the list of forecaster definitions."""
        self.fcList = fcList

    def evaluate(self, model, X_train=None, X_test=None, X_val=None,
                 y_train=None, y_test=None, y_val=None,
                 seed=None, cv=5, is_probabilistic=False):
        """Fit model on training data and score on test data; return results dict."""
        msg = ''
        assert X_train is not None and y_train is not None, "Training data must be provided."
        assert X_test is not None and y_test is not None, "Testing data must be provided."
        st = time.time()
        do_val = X_val is not None
        try:
            model.fit(X_train, y_train)
            st_s = time.time()
            score = model.score(X_test, y_test)
            score_time = time.time() - st_s
            kf = KFold(n_splits=cv, shuffle=False)
            scores_cv = cross_val_score(model, X_test, y_test, cv=kf)
            prediction = model.predict(X_test)
            mse = mean_squared_error(y_test, prediction)
            p = 1 if isinstance(y_train, pd.Series) else len(y_train.columns)
            n = len(np.unique(y_train.index.date))
            score_val = model.score(X_val, y_val) if do_val else -1
            mse_val = mean_squared_error(y_val, model.predict(X_val)) if do_val else -1
            validData = True
        except Exception as e:
            msg += f'ERROR: {model}\n{e}\n\n{traceback.format_exc()}\n'
            validData = False
            score = score_time = mse = -1
            scores_cv = []
            prediction = []
            score_val = mse_val = -1
            n = p = 0

        q_prediction = {}
        score_pinball = score_coverage_50 = score_coverage_90 = -1
        if validData and is_probabilistic:
            try:
                q_prediction = model.predict_quantile(X_test)
                y_tv = y_test.values if hasattr(y_test, 'values') else np.asarray(y_test)
                score_pinball = float(np.mean([
                    mean_squared_error(y_tv.ravel(), q.ravel())
                    for q in q_prediction.values()
                ]))
                qs = sorted(q_prediction.keys())
                if 0.25 in qs and 0.75 in qs:
                    score_coverage_50 = float(np.mean(
                        (y_tv >= q_prediction[0.25]) & (y_tv <= q_prediction[0.75])
                    ))
                if 0.1 in qs and 0.9 in qs:
                    score_coverage_90 = float(np.mean(
                        (y_tv >= q_prediction[0.1]) & (y_tv <= q_prediction[0.9])
                    ))
            except Exception as e:
                msg += f'WARNING: Quantile scoring failed: {e}\n'

        return {
            'model': model, 'valid': int(validData),
            'is_probabilistic': is_probabilistic,
            'score': score, 'score_time': score_time,
            'score_cv': np.mean(scores_cv) if validData else -1,
            'score_adj': adjust_r2(score, n, p) if validData else -1,
            'score_mse': mse, 'score_rmse': np.sqrt(mse) if validData else -1,
            'score_val': score_val,
            'score_adj_val': adjust_r2(score_val, n, p) if (validData and do_val) else -1,
            'score_mse_val': mse_val,
            'score_rmse_val': np.sqrt(mse_val) if (validData and do_val) else -1,
            'score_pinball': score_pinball,
            'score_coverage_50': score_coverage_50,
            'score_coverage_90': score_coverage_90,
            'x-cols': json.dumps(list(X_train.columns)),
            'y-cols': json.dumps(list(y_train.columns)),
            'prediction': prediction if validData else [],
            'q_prediction': q_prediction,
            'scores_cv': scores_cv if validData else [],
            'duration': time.time() - st, 'msg': msg
        }

    def evaluateAll(self, parallel=False):
        """Evaluate all forecasters in self.fcList on the stored training data."""
        if self.X is None or self.y is None:
            self.logger.warning('No training data. Evaluation suspended.')
            return

        self.trainingDate = self.now
        fcData = []
        predictions = []
        q_predictions = []

        valid_ix = self.X[self.X['dataValid']].index
        X = self.X.loc[valid_ix].copy()
        y = self.y.loc[valid_ix].copy()

        if len(y) <= 1:
            self.msg += 'WARNING: Not enough samples'
            return

        if self.train_method == 'train_test_split':
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, train_size=self.train_size, random_state=self.seed)
        elif self.train_method in ['daily_split', 'weekly_split']:
            ix = (X.index.date if self.train_method == 'daily_split'
                  else X.index.isocalendar()['week'].values)
            X_date = np.unique(ix)
            X_train_d, X_test_d, _, _ = train_test_split(
                X_date, X_date, train_size=self.train_size, random_state=self.seed)
            X_train = X.loc[np.isin(ix, X_train_d)]
            X_test = X.loc[np.isin(ix, X_test_d)]
            y_train = y.loc[np.isin(ix, X_train_d)]
            y_test = y.loc[np.isin(ix, X_test_d)]
        else:
            raise ValueError(f'Training method "{self.train_method}" not available.')

        if len(X_train) < self.min_days:
            self.msg += 'WARNING: Not enough samples'
            return

        self.validData = False
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(os.cpu_count() - 2, self.max_workers)
        ) as executor:
            for fc in self.fcList:
                try:
                    fcObj = getattr(fcLib, fc['fun'])(fc['parameter'])
                    self.logger.info(f'evaluating model {fc["name"]}')
                    results = self.evaluate(fcObj, X_train=X_train, X_test=X_test,
                                            y_train=y_train, y_test=y_test,
                                            seed=self.seed, cv=self.cv,
                                            is_probabilistic=fc['probabilistic'])
                    results['name'] = fc['name']
                    predictions.append(results['prediction'])
                    q_predictions.append(results['q_prediction'])
                    del results['prediction']
                    del results['q_prediction']
                    fcData.append(results)
                except Exception as e:
                    msg = f"Failed to instantiate {fc['name']}: {e}\n\n{traceback.format_exc()}\n"
                    self.logger.error(msg)
                    self.msg += msg

        self.fcData = pd.DataFrame(fcData)
        self.predictions = predictions
        self.q_predictions = q_predictions
        self.selectFc()
        for msg in self.fcData['msg'].values:
            if msg != '':
                self.msg += '\n' + msg

    def selectFc(self):
        """Select the best-performing model from trained candidates."""
        self.validData = bool(self.fcData['valid'].max())
        self.fcData['select_score'] = 0
        for k, v in self.select_score.items():
            self.fcData['select_score'] += self.fcData[k] * v
        self.best = self.fcData[self.fcData['valid'] == 1].sort_values(
            'select_score', ascending=False).iloc[0]
        self.bestModel = self.best['model']
        self.bestScore = self.best['score']
        self.bestModelName = self.best['name']

    def predict(self, X):
        """Generate prediction using the selected best model."""
        assert self.bestModel is not None, 'Models must be fit before prediction.'
        return self.bestModel.predict(X)

    def plotPredictions(self):
        """Plot predictions for all trained candidate models against actual values."""
        assert self.fcData is not None, 'Models must be fit before plotting.'
        plt.figure(figsize=(10, 6))
        plt.plot(self.y.index, self.y, label='target', linestyle='dashed')
        for ix, fcResults in self.fcData.iterrows():
            label = f'{fcResults["name"]} - {fcResults["score"]:0.3f} - {fcResults["score_adj"]:0.3f}'
            plt.plot(self.y.index, self.predictions[ix], label=label)
        plt.legend()
        plt.ylabel(self.y.name)
        plt.tight_layout()
        plt.show()
