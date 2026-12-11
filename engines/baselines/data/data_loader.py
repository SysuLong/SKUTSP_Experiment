import os
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader


from utils.tools import StandardScaler
from utils.timefeatures import time_features

import warnings

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='t', cols=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns);
            cols.remove(self.target);
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['pred']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns);
            cols.remove(self.target);
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]

        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq[-1:])

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_My(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='data_',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None, scaler=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val', 'pred']
        if flag == 'val':
            flag = 'test'


        self.features = features
        self.target = target
        self.scale = scale
        if scale:
            if scaler is not None:
                self.scaler = scaler
                self.isNeedFit = False
            else:
                self.scaler = StandardScaler()
                self.isNeedFit = True
        else:
            self.scaler = None

        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path + flag + '.csv'
        self.isAvgAfter = False
        self.isAvg1 = False
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        strs = open(os.path.join(self.root_path, 'sku_store_mean.csv'), encoding='utf-8').readlines()[1:]
        strs = [s.replace('\n', '') for s in strs]
        strs = [s.replace('"', '') for s in strs]
        if self.isAvg1:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): 1.0 for s in strs}
        else:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): float(s.split(',')[2]) for s in strs}

        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')


        maxAvgClip = 5.0
        if self.isAvgAfter:
            len_ = int(len(df_raw) / (self.seq_len + self.pred_len))
            self.thisavg = []
            for i in range(len_):
                thistemp = df_raw[i * (self.seq_len + self.pred_len): self.seq_len + i * (self.seq_len + self.pred_len)]
                avgg = thistemp[self.target].mean()
                self.thisavg.append(avgg)
            allavg = [item for item in self.thisavg for _ in range(self.pred_len + self.seq_len)]
            allavg = pd.Series(allavg)
            df_raw[self.target] = (df_raw[self.target] / allavg).clip(0, maxAvgClip)
        else:
            huaseavg_df = pd.DataFrame([s.split(',') for s in strs], columns=['sku_id', 'store_id', 'avg'])
            huaseavg_df['avg'] = huaseavg_df['avg'].astype(float)
            df_raw['index'] = range(len(df_raw))
            df_raw = df_raw.merge(huaseavg_df, on=['sku_id', 'store_id'], how='left')
            df_raw.sort_values('index', inplace=True)
            df_raw.drop(columns='index', inplace=True)
            df_raw[self.target] = (df_raw[self.target] / df_raw['avg']).clip(0, maxAvgClip)


        if 'sku_id' in df_raw.columns:
            self.huase = df_raw['sku_id']
        else:
            self.huase = None
        if 'store_id' in df_raw.columns:
            self.dianpu = df_raw['store_id']
        else:
            self.dianpu = None
        if 'date' in df_raw.columns:
            self.riqi = df_raw['date']
        else:
            self.riqi = None

        df_raw = df_raw[['date'] + cols + [self.target]]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[:]
            if self.isNeedFit:
                self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data
        if self.inverse:
            self.data_y = df_data.values
        else:
            self.data_y = data
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index * (self.seq_len + self.pred_len)
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        huase = self.getHuase(index)
        if self.isAvgAfter:

            thisavg = self.thisavg[index]
        else:
            thisavg = self.huaseavg[huase]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, huase, thisavg

    def getHuase(self, index):
        s_begin = index * (self.seq_len + self.pred_len)


        if self.dianpu is None:
            return self.huase.iloc[s_begin]
        else:
            return self.huase.iloc[s_begin], self.dianpu.iloc[s_begin]

    def getDate(self, index):
        s_end = (index + 1) * (self.seq_len + self.pred_len)
        if self.riqi is None:
            return ''
        else:
            return self.riqi.iloc[s_end - 3], self.riqi.iloc[s_end - 2], self.riqi.iloc[s_end - 1]

    def __len__(self):
        return int(len(self.data_x) / (self.seq_len + self.pred_len))

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_My_2(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='data_',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None, scaler=None):


        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val', 'pred']
        if flag == 'val':
            flag = 'test'


        self.features = features
        self.target = target
        self.scale = scale
        if scale:
            if scaler is not None:
                self.scaler = scaler
                self.isNeedFit = False
            else:
                self.scaler = StandardScaler()
                self.isNeedFit = True
        else:
            self.scaler = None

        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path + flag + '.csv'
        self.isAvgAfter = False
        self.isAvg1 = False
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        strs = open(os.path.join(self.root_path, 'sku_store_mean.csv'), encoding='utf-8').readlines()[1:]
        strs = [s.replace('\n', '') for s in strs]
        strs = [s.replace('"', '') for s in strs]
        if self.isAvg1:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): 1.0 for s in strs}
        else:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): float(s.split(',')[2]) for s in strs}

        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')


        maxAvgClip = 5.0
        if self.isAvgAfter:
            len_ = int(len(df_raw) / (self.seq_len + self.pred_len))
            self.thisavg = []
            for i in range(len_):
                thistemp = df_raw[i * (self.seq_len + self.pred_len): self.seq_len + i * (self.seq_len + self.pred_len)]
                avgg = thistemp[self.target].mean()
                self.thisavg.append(avgg)
            allavg = [item for item in self.thisavg for _ in range(self.pred_len + self.seq_len)]
            allavg = pd.Series(allavg)
            df_raw[self.target] = (df_raw[self.target] / allavg).clip(0, maxAvgClip)
        else:
            huaseavg_df = pd.DataFrame([s.split(',') for s in strs], columns=['sku_id', 'store_id', 'avg'])
            huaseavg_df['avg'] = huaseavg_df['avg'].astype(float)
            df_raw['index'] = range(len(df_raw))
            df_raw = df_raw.merge(huaseavg_df, on=['sku_id', 'store_id'], how='left')
            df_raw.sort_values('index', inplace=True)
            df_raw.drop(columns='index', inplace=True)
            df_raw[self.target] = (df_raw[self.target] / df_raw['avg']).clip(0, maxAvgClip)


        if 'sku_id' in df_raw.columns:
            self.huase = df_raw['sku_id']
        else:
            self.huase = None
        if 'store_id' in df_raw.columns:
            self.dianpu = df_raw['store_id']
        else:
            self.dianpu = None
        if 'date' in df_raw.columns:
            self.riqi = df_raw['date']
        else:
            self.riqi = None

        df_raw = df_raw[['date'] + cols + [self.target]]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[:]
            if self.isNeedFit:
                self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data
        if self.inverse:
            self.data_y = df_data.values
        else:
            self.data_y = data
        self.data_stamp = data_stamp


        maxlen = self.__len__()
        self.seq_x_list = []
        self.seq_y_list = []
        self.seq_x_mark_list = []
        self.seq_y_mark_list = []
        self.huase_list = []
        self.thisavg_list = []

        for i in range(maxlen):
            seq_x, seq_y, seq_x_mark, seq_y_mark, huase, thisavg = self.getitem_my(i)
            self.seq_x_list.append(seq_x)
            self.seq_y_list.append(seq_y)
            self.seq_x_mark_list.append(seq_x_mark)
            self.seq_y_mark_list.append(seq_y_mark)
            self.huase_list.append(huase)
            self.thisavg_list.append(thisavg)

    def __getitem__(self, index):
        seq_x = self.seq_x_list[index]
        seq_y = self.seq_y_list[index]
        seq_x_mark = self.seq_x_mark_list[index]
        seq_y_mark = self.seq_y_mark_list[index]
        huase = self.huase_list[index]
        thisavg = self.thisavg_list[index]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, huase, thisavg


    def getitem_my(self, index):
        s_begin = index * (self.seq_len + self.pred_len)
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        huase = self.getHuase(index)
        if self.isAvgAfter:

            thisavg = self.thisavg[index]
        else:
            thisavg = self.huaseavg[huase]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, huase, thisavg

    def getHuase(self, index):
        s_begin = index * (self.seq_len + self.pred_len)


        if self.dianpu is None:
            return self.huase.iloc[s_begin]
        else:
            return self.huase.iloc[s_begin], self.dianpu.iloc[s_begin]

    def getDate(self, index):
        s_end = (index + 1) * (self.seq_len + self.pred_len)
        if self.riqi is None:
            return ''
        else:
            return self.riqi.iloc[s_end - 3], self.riqi.iloc[s_end - 2], self.riqi.iloc[s_end - 1]

    def __len__(self):
        return int(len(self.data_x) / (self.seq_len + self.pred_len))

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Cross(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='data_',
                 target='OT', scale=True, cols=None, scaler=None):


        if size == None:
            self.in_len = 24 * 4 * 4
            self.out_len = 24 * 4
        else:
            self.in_len = size[0]
            self.out_len = size[1]

        assert flag in ['train', 'test', 'val', 'pred']
        if flag == 'val':
            flag = 'test'

        self.features = features
        self.target = target
        self.scale = scale
        if scale:
            if scaler is not None:
                self.scaler = scaler
                self.isNeedFit = False
            else:
                self.scaler = StandardScaler()
                self.isNeedFit = True
        else:
            self.scaler = None


        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path + flag + '.csv'
        self.isAvgAfter = False
        self.isAvg1 = False
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        strs = open(os.path.join(self.root_path, 'sku_store_mean.csv'), encoding='utf-8').readlines()[1:]
        strs = [s.replace('\n', '') for s in strs]
        strs = [s.replace('"', '') for s in strs]
        if self.isAvg1:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): 1.0 for s in strs}
        else:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): float(s.split(',')[2]) for s in strs}

        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')


        maxAvgClip = 5.0
        if self.isAvgAfter:
            len_ = int(len(df_raw) / (self.in_len + self.out_len))
            self.thisavg = []
            for i in range(len_):
                thistemp = df_raw[i * (self.in_len + self.out_len): self.in_len + i * (self.in_len + self.out_len)]
                avgg = thistemp[self.target].mean()
                self.thisavg.append(avgg)
            allavg = [item for item in self.thisavg for _ in range(self.in_len + self.out_len)]
            allavg = pd.Series(allavg)
            df_raw[self.target] = (df_raw[self.target] / allavg).clip(0, maxAvgClip)
        else:
            huaseavg_df = pd.DataFrame([s.split(',') for s in strs], columns=['sku_id', 'store_id', 'avg'])
            huaseavg_df['avg'] = huaseavg_df['avg'].astype(float)
            df_raw['index'] = range(len(df_raw))
            df_raw = df_raw.merge(huaseavg_df, on=['sku_id', 'store_id'], how='left')
            df_raw.sort_values('index', inplace=True)
            df_raw.drop(columns='index', inplace=True)
            df_raw[self.target] = (df_raw[self.target] / df_raw['avg']).clip(0, maxAvgClip)


        if 'sku_id' in df_raw.columns:
            self.huase = df_raw['sku_id']
        else:
            self.huase = None
        if 'store_id' in df_raw.columns:
            self.dianpu = df_raw['store_id']
        else:
            self.dianpu = None
        if 'date' in df_raw.columns:
            self.riqi = df_raw['date']
        else:
            self.riqi = None

        df_raw = df_raw[cols + [self.target]]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[:]
            if self.isNeedFit:
                self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values


        self.data_x = data
        self.data_y = data


    def __getitem__(self, index):
        s_begin = index * (self.in_len + self.out_len)
        s_end = s_begin + self.in_len
        r_begin = s_end
        r_end = r_begin + self.out_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]


        huase = self.getHuase(index)
        if self.isAvgAfter:

            thisavg = self.thisavg[index]
        else:
            thisavg = self.huaseavg[huase]

        return seq_x, seq_y, huase, thisavg

    def getHuase(self, index):
        s_begin = index * (self.in_len + self.out_len)


        if self.dianpu is None:
            return self.huase.iloc[s_begin]
        else:
            return self.huase.iloc[s_begin], self.dianpu.iloc[s_begin]

    def getDate(self, index):
        s_end = (index + 1) * (self.in_len + self.out_len)
        if self.riqi is None:
            return ''
        else:
            return self.riqi.iloc[s_end - 3], self.riqi.iloc[s_end - 2], self.riqi.iloc[s_end - 1]

    def __len__(self):
        return int(len(self.data_x) / (self.in_len + self.out_len))

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Path(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='data_',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None, scaler=None):


        if size == None:
            self.seq_len = 24 * 4 * 4

            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]

            self.pred_len = size[1]

        assert flag in ['train', 'test', 'val', 'pred']
        if flag == 'val':
            flag = 'test'


        self.features = features
        self.target = target
        self.scale = scale
        if scale:
            if scaler is not None:
                self.scaler = scaler
                self.isNeedFit = False
            else:
                self.scaler = StandardScaler()
                self.isNeedFit = True
        else:
            self.scaler = None

        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path + flag + '.csv'
        self.isAvgAfter = False
        self.isAvg1 = False
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        strs = open(os.path.join(self.root_path, 'sku_store_mean.csv'), encoding='utf-8').readlines()[1:]
        strs = [s.replace('\n', '') for s in strs]
        strs = [s.replace('"', '') for s in strs]
        if self.isAvg1:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): 1.0 for s in strs}
        else:
            self.huaseavg = {(s.split(',')[0], s.split(',')[1]): float(s.split(',')[2]) for s in strs}

        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')


        maxAvgClip = 5.0
        if self.isAvgAfter:
            len_ = int(len(df_raw) / (self.seq_len + self.pred_len))
            self.thisavg = []
            for i in range(len_):
                thistemp = df_raw[i * (self.seq_len + self.pred_len): self.seq_len + i * (self.seq_len + self.pred_len)]
                avgg = thistemp[self.target].mean()
                self.thisavg.append(avgg)
            allavg = [item for item in self.thisavg for _ in range(self.pred_len + self.seq_len)]
            allavg = pd.Series(allavg)
            df_raw[self.target] = (df_raw[self.target] / allavg).clip(0, maxAvgClip)
        else:
            huaseavg_df = pd.DataFrame([s.split(',') for s in strs], columns=['sku_id', 'store_id', 'avg'])
            huaseavg_df['avg'] = huaseavg_df['avg'].astype(float)
            df_raw['index'] = range(len(df_raw))
            df_raw = df_raw.merge(huaseavg_df, on=['sku_id', 'store_id'], how='left')
            df_raw.sort_values('index', inplace=True)
            df_raw.drop(columns='index', inplace=True)
            df_raw[self.target] = (df_raw[self.target] / df_raw['avg']).clip(0, maxAvgClip)


        if 'sku_id' in df_raw.columns:
            self.huase = df_raw['sku_id']
        else:
            self.huase = None
        if 'store_id' in df_raw.columns:
            self.dianpu = df_raw['store_id']
        else:
            self.dianpu = None
        if 'date' in df_raw.columns:
            self.riqi = df_raw['date']
        else:
            self.riqi = None

        df_raw = df_raw[['date'] + cols + [self.target]]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[:]
            if self.isNeedFit:
                self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data
        if self.inverse:
            self.data_y = df_data.values
        else:
            self.data_y = data
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index * (self.seq_len + self.pred_len)
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        huase = self.getHuase(index)
        if self.isAvgAfter:

            thisavg = self.thisavg[index]
        else:
            thisavg = self.huaseavg[huase]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, huase, thisavg

    def getHuase(self, index):
        s_begin = index * (self.seq_len + self.pred_len)


        if self.dianpu is None:
            return self.huase.iloc[s_begin]
        else:
            return self.huase.iloc[s_begin], self.dianpu.iloc[s_begin]

    def getDate(self, index):
        s_end = (index + 1) * (self.seq_len + self.pred_len)
        if self.riqi is None:
            return ''
        else:
            return self.riqi.iloc[s_end - 3], self.riqi.iloc[s_end - 2], self.riqi.iloc[s_end - 1]

    def __len__(self):
        return int(len(self.data_x) / (self.seq_len + self.pred_len))

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
