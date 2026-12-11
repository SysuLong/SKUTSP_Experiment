import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from utils.tools import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class Dataset_SKUPool(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='data_memd',
                 target='num', scale=True, cols=None, scaler=None):


        if size is None:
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
        self.cols = cols
        self.root_path = root_path

        if 'memd' in data_path or 'emd' in data_path:

            method_name = 'memd' if 'memd' in data_path else 'emd'
            self.data_path = f'data_{flag}_{method_name}.csv'
        else:

            self.data_path = f"{data_path}_{flag}.csv"


        if scale:
            if scaler is not None:
                self.scaler = scaler
                self.isNeedFit = False
            else:
                self.scaler = StandardScaler()
                self.isNeedFit = True
        else:
            self.scaler = None

        self.isAvgAfter = False
        self.isAvg1 = False
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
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

        if self.cols:
            cols_to_use = self.cols.copy()
            if self.target in cols_to_use:
                cols_to_use.remove(self.target)
        else:
            cols_to_use = [col for col in df_raw.columns if col != self.target and col != 'date']

        df_raw = df_raw[cols_to_use + [self.target]]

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
        if hasattr(self, 'isAvgAfter') and self.isAvgAfter:
            thisavg = self.thisavg[index]
        else:
            thisavg = self.huaseavg[huase] if hasattr(self, 'huaseavg') else 1.0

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

    def get_all_products_series(self):
        """Obtain the complete time series of all products"""
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))


        if 'sku_id' in df_raw.columns and 'store_id' in df_raw.columns:
            groups = df_raw.groupby(['sku_id', 'store_id'])
        elif 'sku_id' in df_raw.columns:
            groups = df_raw.groupby('sku_id')
        else:
            raise ValueError("No product identifier found")

        series_dict = {}
        for name, group in groups:

            group = group.sort_values('date')

            target_series = group[self.target].values
            series_dict[name] = target_series

        return series_dict

    def get_all_product_keys(self):
        """Get all unique SKU identifiers"""
        if hasattr(self, 'huase') and hasattr(self, 'dianpu'):
            return list(set(zip(self.huase, self.dianpu)))
        elif hasattr(self, 'huase'):
            return list(set(self.huase))
        else:
            return []


