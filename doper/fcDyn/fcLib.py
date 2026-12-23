# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Library of ML forecaster models following the scikit-learn API.
"""

import sys
import copy
import json
import numpy as np
import pandas as pd

from scipy.stats import uniform as sp_rand
from scipy.stats import randint
from sklearn.metrics import r2_score
from sklearn.base import BaseEstimator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               GradientBoostingRegressor)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

class ForecasterBase():
    """Base class providing fit/predict/score interface for all forecasters."""

    def fit(self, X=None, y=None):
        """Fit the underlying model to X and y."""
        self.model.fit(X, y)
        self.is_fitted_ = True

    def predict(self, X=None):
        """Return model predictions for X."""
        return self.model.predict(X)

    def score(self, X, y):
        """Return R-squared score on X, y."""
        return self.model.score(X, y)

class extratreespipeline(ForecasterBase, BaseEstimator):
    """ExtraTreesRegressor pipeline with PolynomialFeatures pre-processing."""

    def __init__(self, param):
        """Initialize with param dict containing 'polynomialfeatures' and 'extratrees' keys."""
        self.param = param
        self.model = make_pipeline(
            PolynomialFeatures(**param['polynomialfeatures']),
            ExtraTreesRegressor(**param['extratrees'])
        )

class randomforestpipeline(ForecasterBase, BaseEstimator):
    """RandomForestRegressor pipeline with PolynomialFeatures and RobustScaler."""

    def __init__(self, param):
        """Initialize with param dict containing 'polynomialfeatures', 'robustscaler', 'randomforest' keys."""
        self.param = param
        self.model = make_pipeline(
            PolynomialFeatures(**param['polynomialfeatures']),
            RobustScaler(**param['robustscaler']),
            RandomForestRegressor(**param['randomforest'])
        )

class mlpregressor(ForecasterBase, BaseEstimator):
    """Scikit-learn MLPRegressor with built-in hyperparameter search space."""

    def __init__(self, param):
        """Initialize with param dict passed directly to MLPRegressor."""
        self.param = param
        self.model = MLPRegressor(**param)
        self.search_parameters = {
            'grid_small': {
                'hidden_layer_sizes': [100, 300, 600],
                'max_iter': [200, 400, 600],
                'momentum': [0.1, 0.5, 0.9],
                'early_stopping': [True]
            },
            'grid_large': {
                'hidden_layer_sizes': [100, 300, 600],
                'alpha': [0.00005, 0.0001, 0.0002],
                'max_iter': [200, 300, 500, 700],
                'momentum': [0.1, 0.3, 0.5, 0.7, 0.9],
                'learning_rate_init': [0.0001, 0.001, 0.01],
                'early_stopping': [True]
            },
            'randomized': {
                'hidden_layer_sizes': randint(50, 600),
                'alpha': sp_rand(),
                'max_iter': randint(1000, 5000),
                'momentum': sp_rand(),
                'early_stopping': [True]
            }
        }

class randomforest(ForecasterBase, BaseEstimator):
    """Scikit-learn RandomForestRegressor with built-in hyperparameter search space."""

    def __init__(self, param):
        """Initialize with param dict passed directly to RandomForestRegressor."""
        self.param = param
        self.model = RandomForestRegressor(**param)
        self.search_parameters = {
            'grid_small': {
                'n_estimators': [50, 200, 600],
                'min_samples_split': [2, 4, 6, 8],
                'max_features': [1.0, 0.33, 0.66]
            },
            'grid_large': {
                'n_estimators': [50, 100, 200, 300, 400, 500, 600],
                'min_samples_split': [2, 4, 6, 8],
                'min_samples_leaf': [1, 3, 5, 7, 9],
                'max_features': [1.0, 0.33, 0.66],
                'min_weight_fraction_leaf': [0.0, 0.2, 0.4, 0.6, 0.8]
            },
            'randomized': {
                'n_estimators': randint(50, 600),
                'min_samples_split': randint(2, 6),
                'min_samples_leaf': randint(1, 5),
                'max_features': sp_rand(0, 1)
            }
        }

class extratrees(ForecasterBase, BaseEstimator):
    """Scikit-learn ExtraTreesRegressor with built-in hyperparameter search space."""

    def __init__(self, param):
        """Initialize with param dict passed directly to ExtraTreesRegressor."""
        self.param = param
        self.model = ExtraTreesRegressor(**param)
        self.search_parameters = {
            'grid_small': {
                'n_estimators': [50, 200, 600],
                'min_samples_split': [2, 4, 6, 8],
                'max_features': [1.0, 0.33, 0.66]
            },
            'grid_large': {
                'n_estimators': [50, 100, 200, 300, 400, 500, 600],
                'min_samples_split': [2, 4, 6, 8],
                'min_samples_leaf': [1, 3, 5, 7, 9],
                'max_features': [1.0, 0.33, 0.66],
                'min_weight_fraction_leaf': [0.0, 0.2, 0.4, 0.6, 0.8]
            },
            'randomized': {
                'n_estimators': randint(50, 600),
                'min_samples_split': randint(2, 6),
                'min_samples_leaf': randint(1, 5),
                'max_features': sp_rand(0, 1)
            }
        }

class gradientboosting(ForecasterBase, BaseEstimator):
    """GradientBoostingRegressor supporting single or multi-target output."""

    def __init__(self, param):
        """Initialize with param dict; 'targets' key selects 'multiple' (default) or 'single'."""
        self.param = param
        if 'targets' not in param:
            targets = 'multiple'
        else:
            targets = param.pop('targets')

        if targets == 'multiple':
            self.model = MultiOutputRegressor(
                GradientBoostingRegressor(**param['GBR']),
                **param['MultiOutputRegressor']
            )
            self.search_parameters = {
                'grid_small': {
                    'estimator__n_estimators': [50, 200, 350],
                    'estimator__max_depth': [1, 5]
                },
                'grid_large': {
                    'estimator__n_estimators': [50, 100, 200, 300, 400, 500, 600],
                    'estimator__min_samples_split': [2, 4, 6, 8],
                    'estimator__min_samples_leaf': [1, 3, 5, 7, 9],
                    'estimator__max_depth': [1, 2, 3, 4, 5],
                    'estimator__max_features': [1.0, 0.33, 0.66],
                    'estimator__min_weight_fraction_leaf': [0.0, 0.2, 0.4, 0.6, 0.8]
                },
                'randomized': {
                    'estimator__n_estimators': randint(50, 600),
                    'estimator__min_samples_split': randint(2, 6),
                    'estimator__min_samples_leaf': randint(1, 5),
                    'estimator__max_depth': randint(1, 5),
                    'estimator__max_features': sp_rand(0, 1)
                }
            }
        elif targets == 'single':
            self.model = GradientBoostingRegressor(**param['GBR'])
            self.search_parameters = {
                'grid_small': {
                    'n_estimators': [50, 100, 200, 400, 600],
                    'min_samples_split': [2, 4, 6, 8],
                    'min_samples_leaf': [1, 3, 5, 7],
                    'max_depth': [1, 2, 3],
                    'max_features': [1.0, 0.33, 0.66]
                },
                'grid_large': {
                    'n_estimators': [50, 100, 200, 300, 400, 500, 600],
                    'min_samples_split': [2, 4, 6, 8],
                    'min_samples_leaf': [1, 3, 5, 7, 9],
                    'max_depth': [1, 2, 3, 4, 5],
                    'max_features': [1.0, 0.33, 0.66],
                    'min_weight_fraction_leaf': [0.0, 0.2, 0.4, 0.6, 0.8]
                },
                'randomized': {
                    'n_estimators': randint(50, 600),
                    'min_samples_split': randint(2, 6),
                    'min_samples_leaf': randint(1, 5),
                    'max_depth': randint(1, 5),
                    'max_features': sp_rand(0, 1)
                }
            }

class sarimax_with_forecast(ForecasterBase, BaseEstimator):
    """Statsmodels SARIMAX with exogenous weather forecast inputs."""

    def __init__(self, order_1, order_2, order_3, seasonal_order_1, seasonal_order_2,
                 seasonal_order_3, seasonal_order_4, trend, full_output, callback,
                 return_params, X_column_categories):
        """Store SARIMAX order parameters; all args set at init to match the sklearn API."""
        self.search_parameters = {
            'grid_small': {
                'order_1': [1, 2, 3], 'order_2': [0, 1], 'order_3': [0, 1],
                'seasonal_order_1': [0], 'seasonal_order_2': [1],
                'seasonal_order_3': [1], 'seasonal_order_4': [4, 5]
            },
            'grid_large': {
                'order_1': [1, 2, 3], 'order_2': [0, 1, 2], 'order_3': [0, 1, 2],
                'seasonal_order_1': [0], 'seasonal_order_2': [1],
                'seasonal_order_3': [1, 2], 'seasonal_order_4': [4, 5],
                'trend': [None, 'n', 'c', 't', 'ct']
            },
            'randomized': {
                'order_1': randint(0, 4), 'order_2': randint(0, 4), 'order_3': randint(0, 4),
                'seasonal_order_1': randint(0, 12), 'seasonal_order_2': randint(0, 12),
                'seasonal_order_3': randint(0, 12), 'seasonal_order_4': randint(0, 12),
                'trend': [None, 'n', 'c', 't', 'ct']
            }
        }
        self.order_1 = order_1
        self.order_2 = order_2
        self.order_3 = order_3
        self.seasonal_order_1 = seasonal_order_1
        self.seasonal_order_2 = seasonal_order_2
        self.seasonal_order_3 = seasonal_order_3
        self.seasonal_order_4 = seasonal_order_4
        self.trend = trend
        self.full_output = full_output
        self.callback = callback
        self.return_params = return_params
        self.X_column_categories = X_column_categories

    def fit(self, X, y, return_summary=False, debug=False):
        """Fit SARIMAX to y with exogenous X, selecting one column per category."""
        self.prediction_columns = len(y.columns)
        cols = []
        X = X.copy(deep=True)
        for category in self.X_column_categories:
            cats = [c for c in X.columns if c.startswith(category)]
            cols.append(cats[0] if len(cats) > 1 else cats)
        X = X[cols].values
        self.model = SARIMAX(
            y[y.columns[0]], exog=X,
            order=(self.order_1, self.order_2, self.order_3),
            seasonal_order=(self.seasonal_order_1, self.seasonal_order_2,
                            self.seasonal_order_3, self.seasonal_order_4),
            trend=self.trend
        )
        fit_res = self.model.fit(
            full_output=self.full_output, callback=self.callback,
            return_params=self.return_params, disp=int(debug)
        )
        self.res_params = fit_res.params
        if return_summary:
            return fit_res.summary()

    def predict(self, X):
        """Return forecasts for each row of X, extending short forecasts by repeating last value."""
        X = X.copy(deep=True)
        for category in self.X_column_categories:
            cats = [c for c in X.columns if c.startswith(category)]
            diff = self.prediction_columns - len(cats)
            if diff > 0:
                for i in range(1, diff + 1):
                    col = '{}_Add_{}'.format(category, i)
                    X[col] = X[cats[-1]]
                    cats.append(col)
        all_cols = []
        for category in self.X_column_categories:
            all_cols.extend([c for c in X.columns if c.startswith(category)])
        X = X[all_cols]
        result = pd.DataFrame(columns=range(self.prediction_columns))
        for row in X.index:
            X_pred = pd.DataFrame()
            for category in self.X_column_categories:
                cats = [c for c in X.columns if c.startswith(category)]
                X_pred[cats[0]] = X.loc[row, cats].T.values
            ix = pd.Series(index=range(len(X_pred)), dtype='object')
            ix[0] = row
            ix[1:] = ix[0] + pd.to_timedelta(ix.index[1:], unit='hours')
            X_pred.index = ix
            X_pred = X_pred.astype(float)
            res = self.model.filter(self.res_params)
            predict = res.forecast(steps=len(X_pred.index), exog=X_pred.values).T
            result.loc[row] = predict.values.T
        return result.values

    def score(self, X, y):
        """Return R-squared score comparing predictions to y."""
        return r2_score(y, self.predict(X))

class time_of_day_temperature(ForecasterBase, BaseEstimator):
    """Linear regression model per hour of day, driven by outdoor air temperature."""

    def __init__(self, param):
        """Initialize with param dict specifying 'oat_col_identifier' and 'y_ts' (minutes)."""
        self.param = param
        self.model = pd.DataFrame()
        self.fc_horizon = 0

    def round_to_closest(self, x, ts, n=4, lim_min=0, lim_max=1e3):
        """Round x to nearest ts multiple, clamped to [lim_min, lim_max]."""
        if lim_min == 'ts':
            lim_min = ts
        if lim_max == 'ts':
            lim_max = ts
        return max(lim_min, min(lim_max, round(ts * round(x / ts), n)))

    def fit(self, X, y):
        """Fit one LinearRegression per hour bin using OAT column from X."""
        y_ts = float(self.param['y_ts'])
        self.fc_horizon = len(y.columns) * y_ts / 60
        y_hrs = np.arange(0, 24 + max(0, self.fc_horizon), y_ts / 60) + y_ts / 60
        bins_X = {self.round_to_closest(h, y_ts / 60): [] for h in y_hrs}
        bins_y = {self.round_to_closest(h, y_ts / 60): [] for h in y_hrs}
        for ix in y.index:
            for c in y.loc[ix].index:
                y_hr = ix.hour + ix.minute / 60 + (int(c.split('_')[-1]) + 1) * y_ts / 60
                if y_hr > max(y_hrs):
                    y_hr -= max(y_hrs)
                y_hrint = int(round(y_hr, 0)) % 24
                y_hr = self.round_to_closest(y_hr, y_ts / 60)
                bins_X[y_hr].append(X.loc[ix, f'{self.param["oat_col_identifier"]}_{y_hrint}'])
                bins_y[y_hr].append(y.loc[ix, c])
        for c in bins_y:
            X_arr = np.array(bins_X[c]).reshape(-1, 1)
            y_arr = np.array(bins_y[c]).reshape(-1, 1)
            if len(X_arr) > 2:
                m = LinearRegression()
                m.fit(X_arr, y_arr)
                self.model.loc[c, 'intercept'] = m.intercept_[0]
                self.model.loc[c, 'slope'] = m.coef_[0][0]
                self.model.loc[c, 'size'] = len(X_arr)
            else:
                self.model.loc[c, 'intercept'] = 0
                self.model.loc[c, 'slope'] = 1
                self.model.loc[c, 'size'] = 0

    def predict(self, X):
        """Predict using the per-hour linear regression models."""
        y_ts = float(self.param['y_ts'])
        y_pred = {}
        for ix in X.index:
            y_hrs_start = ix.hour + self.round_to_closest(ix.minute, y_ts) / 60
            y_hrs = np.arange(y_hrs_start, y_hrs_start + self.fc_horizon - 1e-3, y_ts / 60)
            y_hrs += y_ts / 60
            y_pred[ix] = []
            for y_hr in y_hrs:
                y_hrint = int(round(y_hr, 0)) % 24
                y_hr = self.round_to_closest(y_hr, y_ts / 60)
                b = self.model.loc[y_hr, 'intercept']
                m = self.model.loc[y_hr, 'slope']
                y_pred[ix].append(b + m * X.loc[ix, f'{self.param["oat_col_identifier"]}_{y_hrint}'])
        return pd.DataFrame(y_pred).transpose().values

    def score(self, X, y):
        """Return R-squared score on X, y."""
        return r2_score(y, self.predict(X))

class quantileregressionforest(BaseEstimator):
    """Quantile Regression Forest with empirical leaf-node quantile intervals.

    The class attribute is_probabilistic = True signals downstream code to call
    predict_quantile for interval outputs alongside the median point prediction.
    """

    is_probabilistic = True

    def __init__(self, param):
        """Initialize with param dict; 'quantiles' key sets default output quantile levels."""
        self.param = param
        param = copy.deepcopy(param)
        self.quantiles = param.pop('quantiles', [0.1, 0.25, 0.5, 0.75, 0.9])
        self.model = RandomForestRegressor(**param)
        self._leaf_targets = None
        self.search_parameters = {
            'grid_small': {
                'n_estimators': [50, 100, 400],
                'min_samples_split': [2, 4, 8],
                'max_features': [1.0, 0.33, 0.66]
            },
            'grid_large': {
                'n_estimators': [50, 100, 200, 300, 400, 500, 600],
                'min_samples_split': [2, 4, 6, 8],
                'min_samples_leaf': [1, 3, 5, 7, 9],
                'max_features': [1.0, 0.33, 0.66],
                'min_weight_fraction_leaf': [0.0, 0.2, 0.4, 0.6, 0.8]
            },
            'randomized': {
                'n_estimators': randint(50, 600),
                'min_samples_split': randint(2, 6),
                'min_samples_leaf': randint(1, 5),
                'max_features': sp_rand(0, 1)
            }
        }

    def fit(self, X, y):
        """Train RF and cache training targets per leaf node for quantile lookup."""
        self.model.fit(X, y)
        leaf_ids = self.model.apply(X)
        y_vals = y.values if hasattr(y, 'values') else np.asarray(y)
        self._leaf_targets = []
        for t in range(self.model.n_estimators):
            leaf_dict = {}
            for s, lid in enumerate(leaf_ids[:, t]):
                if lid not in leaf_dict:
                    leaf_dict[lid] = []
                leaf_dict[lid].append(y_vals[s])
            self._leaf_targets.append(leaf_dict)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Return point prediction as the median (q=0.5) of the QRF distribution."""
        return self.predict_quantile(X, quantiles=[0.5])[0.5]

    def predict_quantile(self, X, quantiles=None):
        """Return dict {quantile: ndarray(n_samples, n_outputs)} for requested quantile levels."""
        if quantiles is None:
            quantiles = self.quantiles
        if self._leaf_targets is None:
            raise RuntimeError("Model must be fitted before predict_quantile.")
        leaf_ids = self.model.apply(X)
        n_test = leaf_ids.shape[0]
        q_results = {q: [] for q in quantiles}
        _sample0 = next(iter(self._leaf_targets[0].values()))[0]
        n_out = len(_sample0) if hasattr(_sample0, '__len__') else 1
        for s in range(n_test):
            all_targets = []
            for t in range(self.model.n_estimators):
                lid = leaf_ids[s, t]
                all_targets.extend(self._leaf_targets[t].get(lid, []))
            if all_targets:
                targets_arr = np.array(all_targets)
                for q in quantiles:
                    q_results[q].append(np.quantile(targets_arr, q, axis=0))
            else:
                for q in quantiles:
                    q_results[q].append(np.zeros(n_out))
        return {q: np.array(q_results[q]) for q in quantiles}

    def score(self, X, y):
        """Return R-squared score computed on median (point) predictions."""
        return self.model.score(X, y)

class forecasters():
    """Storage and utility class for a collection of forecaster definitions."""

    def __init__(self, forecaster_list):
        """Initialize with a list of forecaster definition dicts."""
        self.forecasters = forecaster_list

    def format_output(self, forecaster, search):
        """Extract best score, parameters, and full results table from a CV search object."""
        score = np.sqrt(-search.best_score_)
        parameters = search.best_params_
        if forecaster['fun'] in ['gradientboosting']:
            temp = {k.replace('estimator__', ''): v for k, v in parameters.items()}
            parameters = {'MultiOutputRegressor': {}, 'GBR': temp}
        elif forecaster['fun'] in ['sarimax_with_forecast']:
            for k in ['full_output', 'callback', 'return_params', 'trend', 'X_column_categories']:
                parameters[k] = forecaster['parameter'][k]
        cv_results = search.cv_results_
        all_res = pd.DataFrame({
            'parameters': [json.dumps(p) for p in cv_results['params']],
            'mean_test_score': np.sqrt(-cv_results['mean_test_score']),
            'rank_test_score': cv_results['rank_test_score'],
            'mean_score_time': cv_results['mean_score_time'],
            'mean_fit_time': cv_results['mean_fit_time'],
            'mean_train_score': np.sqrt(-cv_results['mean_train_score'])
        })
        all_res = all_res.sort_values('mean_test_score').reset_index(drop=True)
        return score, parameters, all_res

    def tune_hyperparameters(self, X, y, method='grid_small', cv=None, n_forecasters=5,
                             n_jobs=None, n_iter=100, random_state=42,
                             scoring='neg_mean_squared_error'):
        """Run GridSearchCV or RandomizedSearchCV over all tunable forecasters.

        Stores results in self.tuned_forecasters, self.result_tuning, self.result_all.
        """
        result = pd.DataFrame(columns=['score', 'forecaster', 'parameters'])
        i = 0
        self.tuned_forecasters = []
        self.result_tuning = None
        self.result_search = {}
        self.result_all = pd.DataFrame()
        self.result_sep = {}
        completed = []

        for forecaster in self.forecasters:
            model_class = getattr(sys.modules[__name__], forecaster['fun'])
            parameters = copy.deepcopy(forecaster['parameter'])
            try:
                model = model_class(parameters)
            except TypeError:
                model = model_class(**parameters)

            if not hasattr(model, 'search_parameters'):
                continue
            elif forecaster['fun'] in completed:
                continue

            if 'grid_custom' in forecaster:
                model.search_parameters['grid_custom'] = forecaster['grid_custom']
            model_params = model.search_parameters[method]
            if forecaster['fun'] not in ['sarimax_with_forecast']:
                model = model.model

            _high_mem_models = {'randomforest', 'extratrees'}
            if forecaster['fun'] in _high_mem_models:
                cv_n_jobs = 1
                if hasattr(model, 'n_jobs'):
                    model.set_params(n_jobs=-1)
            else:
                cv_n_jobs = n_jobs
                if n_jobs not in (None, 1):
                    if hasattr(model, 'n_jobs'):
                        model.set_params(n_jobs=1)
                    if hasattr(model, 'estimator') and hasattr(model.estimator, 'n_jobs'):
                        model.estimator.set_params(n_jobs=1)

            if 'grid' in method:
                search = GridSearchCV(model, model_params, cv=cv, scoring=scoring,
                                      n_jobs=cv_n_jobs, return_train_score=True,
                                      pre_dispatch='n_jobs')
                search.fit(X, y)
            elif method == 'randomized':
                search = RandomizedSearchCV(model, model_params, n_iter=n_iter, cv=cv,
                                            scoring=scoring, n_jobs=cv_n_jobs,
                                            random_state=random_state,
                                            return_train_score=True,
                                            pre_dispatch='n_jobs')
                search.fit(X, y)
            else:
                raise ValueError(f'Hyperparameter search method "{method}" not supported.')

            self.result_search[forecaster['fun']] = search
            score, parameters, all_res = self.format_output(forecaster, search)
            cv_results = search.cv_results_
            all_res_flat = pd.DataFrame(cv_results['params'])
            all_res_flat['mean_test_score'] = np.sqrt(-cv_results['mean_test_score'])
            all_res_flat['rank_test_score'] = cv_results['rank_test_score']
            all_res_flat['mean_score_time'] = cv_results['mean_score_time']
            all_res_flat['mean_fit_time'] = cv_results['mean_fit_time']
            all_res_flat['mean_train_score'] = np.sqrt(-cv_results['mean_train_score'])
            all_res_flat = all_res_flat.sort_values('mean_test_score').reset_index(drop=True)
            self.result_sep[forecaster['fun']] = all_res_flat
            all_res.insert(0, 'forecaster', forecaster['fun'])
            self.result_all = pd.concat([self.result_all, all_res], ignore_index=True)
            result.loc[i, 'score'] = score
            result.loc[i, 'forecaster'] = forecaster['fun']
            result.loc[i, 'parameters'] = [parameters]
            i += 1
            completed.append(forecaster['fun'])

        result['score'] = pd.to_numeric(result['score'])
        self.result_tuning = result
        self.result_all = self.result_all.sort_values('mean_test_score').reset_index(drop=True)
        best_all = self.result_all.nsmallest(n_forecasters, 'mean_test_score').reset_index(drop=True)
        for row in best_all.index:
            fc_name = best_all.loc[row, 'forecaster']
            parameters = json.loads(best_all.loc[row, 'parameters'])
            fc_source = next((f for f in self.forecasters if f['fun'] == fc_name), {})
            self.tuned_forecasters.append({
                'name': '{}_{}_autotuned'.format(fc_name, row),
                'fun': fc_name,
                'parameter': parameters,
                'probabilistic': fc_source.get('probabilistic', False),
                'description': '{} tuned by tune_hyperparameters()'.format(fc_name)
            })
        return self.tuned_forecasters, self.result_tuning, self.result_all

# Forecaster definition dicts
extra_trees_pipeline = {
    'name': 'extra_trees_pipeline',
    'fun': 'extratreespipeline',
    'parameter': {
        'polynomialfeatures': {'include_bias': False},
        'extratrees': {'min_samples_split': 6, 'min_samples_leaf': 2, 'max_features': 0.4}
    },
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'ExtraTreesRegressor pipeline with PolynomialFeatures pre-processing.'
}

random_forest_pipeline = {
    'name': 'random_forest_pipeline',
    'fun': 'randomforestpipeline',
    'parameter': {
        'polynomialfeatures': {'interaction_only': False},
        'robustscaler': {},
        'randomforest': {
            'min_samples_split': 13, 'min_samples_leaf': 5,
            'max_features': 0.25, 'bootstrap': False
        }
    },
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'RandomForestRegressor pipeline with PolynomialFeatures and RobustScaler.'
}

multi_layer_perceptron = {
    'name': 'multi_layer_perceptron',
    'fun': 'mlpregressor',
    'parameter': {'max_iter': 5000, 'early_stopping': True},
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'MLPRegressor with default parameters and early stopping enabled.'
}

random_forest = {
    'name': 'random_forest',
    'fun': 'randomforest',
    'parameter': {},
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'RandomForestRegressor with default parameters.'
}

extra_trees = {
    'name': 'extra_trees',
    'fun': 'extratrees',
    'parameter': {},
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'ExtraTreesRegressor with default parameters.'
}

gradient_boosting = {
    'name': 'gradient_boosting',
    'fun': 'gradientboosting',
    'parameter': {
        'targets': 'multiple',
        'GBR': {'max_depth': 3},
        'MultiOutputRegressor': {}
    },
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'GradientBoostingRegressor wrapped in MultiOutputRegressor for multi-step output.'
}

todt = {
    'name': 'todt',
    'fun': 'time_of_day_temperature',
    'parameter': {'oat_col_identifier': 'temp_air', 'y_ts': 15},
    'requires_forecast': True,
    'probabilistic': False,
    'description': 'Per-hour linear regression model driven by outdoor air temperature.'
}

quantile_random_forest = {
    'name': 'quantile_random_forest',
    'fun': 'quantileregressionforest',
    'parameter': {'quantiles': [0.1, 0.25, 0.5, 0.75, 0.9]},
    'requires_forecast': True,
    'probabilistic': True,
    'description': 'Quantile Regression Forest with empirical leaf-node quantile intervals.'
}

forecaster_list = [
    extra_trees_pipeline, random_forest_pipeline,
    multi_layer_perceptron, random_forest, extra_trees,
    gradient_boosting, todt, quantile_random_forest
]
