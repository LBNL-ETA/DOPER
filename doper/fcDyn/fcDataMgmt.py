# Distributed Optimal and Predictive Energy Resources (DOPER) Copyright (c) 2019
# The Regents of the University of California, through Lawrence Berkeley
# National Laboratory (subject to receipt of any required approvals
# from the U.S. Dept. of Energy). All rights reserved.

"""Distributed Optimal and Predictive Energy Resources
Data management for the fcDyn forecaster framework (record I/O, reshape, backup).
"""

import io
import json
import logging
import traceback

import numpy as np
import pandas as pd

from datetime import datetime, timedelta

from . import fcLib

class DataManager():
    """Manages training record storage, retrieval, reshaping, and backup for fcDyn."""

    def __init__(self, params={}, debug=False, uid='root'):
        """Initialize with optional params dict; creates empty record ready to accept observations."""
        self.debug = debug
        self.uid = uid
        self.updateParams(params)
        self.data = None
        self.X = None
        self.y = None
        self.dataDf = None
        self.dataDfLong = None
        self.backupDate = None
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
        if self.data:
            self.updateData(self.data)
        else:
            self.initRecord()

    def updateParams(self, params={}):
        """Update instance attributes from params dict."""
        self.params = params
        self.colList = self.params.get('colList', [])
        self.scadaColumnList = self.params.get('scadaColumnList', [])
        self.targetColName = self.params.get('targetColName', None)
        self.backupData = self.params.get('backupData', True)
        self.backupPath = self.params.get('backupPath', './data.csv')
        self.backupInterval = self.params.get('backupInterval', 7 * 24 * 60 * 60)
        self.unpackHourly = bool(self.params.get('unpackHourly', True))
        self.now = self.params.get('now', datetime.now())
        self.dataMeta = self.params.get('csvMetaData', {})
        self.targetMulticol = isinstance(self.targetColName, list)
        try:
            self.backupInterval = int(self.backupInterval)
        except Exception:
            self.backupInterval = 7 * 24 * 60 * 60

    def unpackRecord(self):
        """Unpack record DataFrame into X and y attributes using targetColName."""
        self.data = {}
        self.X = None
        self.y = None
        valid = True
        if self.dataDf is None or self.dataDf.shape[0] == 0:
            return
        if self.unpackHourly:
            if self.dataMeta == {}:
                self.msg += 'WARNING: Cannot unpack hourly data without metadata\n'
                self.unpackHourly = False
                dataDf = self.dataDf.copy()
            else:
                self.reshapeTsData()
                dataDf = self.dataDfLong.copy()
        else:
            dataDf = self.dataDf.copy()
        dataDf = dataDf.sort_index()
        dfColsList = list(dataDf.columns)
        if self.targetColName is None:
            valid = False
            self.msg += f'Target column {self.targetColName} not provided.\n'
        else:
            for c in (self.targetColName if self.targetMulticol else [self.targetColName]):
                if c not in dfColsList:
                    valid = False
                    self.msg += f'Target column {c} not found in data.\n'
        if valid:
            for c in (self.targetColName if self.targetMulticol else [self.targetColName]):
                dfColsList.remove(c)
            self.X = dataDf[dfColsList]
            self.y = dataDf[self.targetColName]
            if self.targetMulticol:
                self.y = self.y.sum(axis=1)
        self.data = {'X': self.X, 'y': self.y}

    def initRecord(self):
        """Initialize an empty record DataFrame from colList."""
        colList = self.colList
        if colList is not None:
            for col in colList:
                self.dataMeta[col] = {}
        if 'timestamp' in colList:
            colList.remove('timestamp')
        self.dataDf = pd.DataFrame(columns=colList)
        self.unpackRecord()

    def addRecord(self, newRecord):
        """Add a new observation row to the training record DataFrame."""
        timestamp = list(newRecord.keys())[0]
        newData = newRecord[timestamp]
        newDataFormatted = {}
        new_cols = []

        for field, fieldData in newData.items():
            if type(fieldData) is list:
                if field not in self.dataMeta:
                    self.dataMeta[field] = {'tsIndexed': True, 'tsCount': len(fieldData)}
                if self.dataMeta[field].get('tsIndexed') is False:
                    self.dataMeta[field] = {'tsIndexed': True, 'tsCount': len(fieldData)}
                    self.dataDf = self.dataDf.rename(columns={field: f'{field}_0'})
                if len(fieldData) > self.dataMeta[field].get('tsCount'):
                    self.dataMeta[field]['tsCount'] = len(fieldData)
                for ii, indexedFieldData in enumerate(fieldData):
                    indexedFieldName = f'{field}_{ii}'
                    if indexedFieldName not in self.dataDf.columns:
                        new_cols.append(indexedFieldName)
                    newDataFormatted[indexedFieldName] = indexedFieldData
            else:
                if field not in self.dataMeta:
                    self.dataMeta[field] = {'tsIndexed': False}
                if field not in self.dataDf.columns:
                    new_cols.append(field)
                newDataFormatted[field] = fieldData

        # Add all new columns at once to avoid fragmented DataFrame
        if new_cols:
            self.dataDf = self.dataDf.reindex(
                columns=list(self.dataDf.columns) + new_cols
            )

        self.dataDf.loc[pd.to_datetime(timestamp)] = newDataFormatted
        self.unpackRecord()

    def saveRecord(self):
        """Save the current record DataFrame to self.backupPath as CSV."""
        if not self.backupData:
            return
        try:
            self.dataDf.to_csv(self.backupPath)
            self.backupDate = self.now
        except Exception as e:
            self.msg += f'Could not write training data to {self.backupPath}: {e}\n\n{traceback.format_exc()}\n'

    def readRecord(self, inputPath=None, dataMeta=None):
        """Read training data from CSV at inputPath and unpack into X and y."""
        try:
            if dataMeta is not None and dataMeta != {}:
                self.dataMeta = dataMeta
            dataDf = pd.read_csv(inputPath, index_col=0)
            dataDf.index = pd.to_datetime(dataDf.index)
            self.dataDf = dataDf
            self.unpackRecord()
        except Exception as e:
            self.msg += f'Could not read training data from {inputPath}: {e}\n\n{traceback.format_exc()}\n'

    def checkRecordBackup(self):
        """Trigger a data backup if the backup interval has elapsed since the last save."""
        curTime = self.now
        if not self.backupDate:
            self.backupDate = curTime
        if curTime - self.backupDate > timedelta(seconds=self.backupInterval):
            self.logger.info('saving training data to file')
            self.saveRecord()

    def combineDataRecords(self, dataScada, dataWeather, ts=None, writeRecord=True):
        """Combine SCADA and weather forecast records and add to the training dataset."""
        dataDict = {}
        dataScada = json.loads(dataScada)
        dataWeather = pd.read_json(io.StringIO(dataWeather))
        keysCols = list(dataScada.keys())
        keysRows = list(dataScada[keysCols[0]].keys())
        dataScadaList = [{cc: dataScada[cc][rr] for cc in keysCols} for rr in keysRows]
        valid = True
        cols = self.scadaColumnList + (self.targetColName if self.targetMulticol
                                       else [self.targetColName])
        for val in dataScadaList:
            if val.get('name') not in cols:
                continue
            dataDict[val.get('name')] = val.get('value')
            if not val.get('valid'):
                valid = False
        dataDict['dataValid'] = valid
        for col in dataWeather.columns:
            dataDict[col] = list(dataWeather[col])
        if ts is None:
            ts = dataWeather.first_valid_index()
        newRecord = {ts: dataDict}
        if writeRecord:
            self.addRecord(newRecord)
        else:
            return newRecord

    def incrementTimestamp(self, ts, inc):
        """Increment a timestamp by inc hours."""
        if type(ts) is str:
            ts = datetime.strptime(ts, self.dtFormat) + timedelta(hours=inc)
            return ts.strftime(self.dtFormat)
        return ts + pd.Timedelta(hours=inc)

    def reshapeTsData(self):
        """Transform wide-format hourly forecast columns into long-format training rows."""
        if self.dataMeta == {}:
            return None
        df = self.dataDf.copy()
        df2 = None
        df.reset_index(inplace=True)
        df = df.rename(columns={'index': 'timestamp'})
        df.timestamp = pd.to_datetime(df.timestamp)
        columnsScalar = []
        columnsIndexed = []
        hMax = 0
        for colName, colData in self.dataMeta.items():
            if colData.get('tsIndexed'):
                columnsIndexed.append(colName)
                hMax = max(hMax, colData.get('tsCount'))
            else:
                columnsScalar.append(colName)
        df['hIndex'] = None
        columnsScalar += ['timestamp']
        df0 = df.copy()[columnsScalar]
        for hh in range(0, hMax):
            hCols = ['timestamp', 'hIndex'] + [f'{c}_{hh}' for c in columnsIndexed]
            hColRename = {f'{c}_{hh}': c for c in columnsIndexed}
            hCols = [v for v in hCols if v in df.columns]
            dfh = df.copy()[hCols]
            dfh['hIndex'] = hh
            dfh = dfh.rename(columns=hColRename)
            dfh['timestamp'] = dfh['timestamp'].apply(lambda y: self.incrementTimestamp(y, hh))
            dfh = dfh.merge(df0, how='left', on='timestamp')
            df2 = dfh.copy() if df2 is None else pd.concat([df2, dfh])
        if df2 is None:
            df2 = self.dataDf
        else:
            df2.set_index('timestamp', inplace=True)
        self.dataDfLong = df2
