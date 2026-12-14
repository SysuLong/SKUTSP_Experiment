from data.data_loader import Dataset_SKUPool
from exp.exp_basic import Exp_Basic
from models.SKUTSP_model import SKUTSP_Model
from optimizers import Muon
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.nn import DataParallel

import os
import time
import json
import pickle

import warnings

warnings.filterwarnings('ignore')


class Exp_skutsp(Exp_Basic):
    def __init__(self, args):
        super(Exp_skutsp, self).__init__(args)

    def _build_model(self):

        model = SKUTSP_Model(
            self.args.data_dim,
            self.args.in_len,
            self.args.out_len,
            self.args.seg_len,
            self.args.win_size,
            self.args.factor,
            self.args.d_model,
            self.args.d_ff,
            self.args.n_heads,
            self.args.e_layers,
            self.args.dropout,
            self.args.baseline,
            self.device
        ).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data_SKUPOOL(self, flag, scaler):
        args = self.args

        data_dict = {
            'custom': Dataset_SKUPool,
        }
        Data = data_dict[self.args.data]

        if flag == 'test':
            shuffle_flag = False
            drop_last = True
            batch_size = args.batch_size
        elif flag == 'pred':
            shuffle_flag = False
            drop_last = False
            batch_size = 1
        else:
            shuffle_flag = True
            drop_last = True
            batch_size = args.batch_size

        thisscaler = None if flag == 'train' else scaler

        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.in_len, args.out_len],
            features=args.features,
            target=args.target,
            cols=args.cols,
            scaler=thisscaler,
            scale=self.args.scale,
        )

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )

        return data_set, data_loader

    def _select_optimizer(self):
        if self.args.optimizer == 'Muon':
            model_optim = Muon(self.model, self.args)
            with open('optimizer_groups.json', 'w', encoding='utf-8') as stream:
                json.dump(model_optim.description, stream, indent=2)
            return model_optim
        optimizer_class = getattr(optim, self.args.optimizer)
        model_optim = optimizer_class(self.model.parameters(), lr=self.args.learning_rate,
                                      weight_decay=self.args.weight_decay)
        return model_optim

    def _select_criterion(self):
        criterion = nn.L1Loss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        total_loss = []
        with torch.no_grad():
            for i, (batch_x,batch_y, huase, avgs) in enumerate(vali_loader):
                pred, true = self._process_one_batch(
                    vali_data, batch_x, batch_y,self.scaler)

                outputs=pred
                batch_y =true

                outputs = outputs * self.scaler.std[-1] + self.scaler.mean[-1]
                batch_y = batch_y * self.scaler.std[-1] + self.scaler.mean[-1]

                pred = outputs
                true = batch_y

                if self.args.ishuaseavg:
                    if vali_data.isAvgAfter:
                        multipliers = avgs
                    else:
                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))
                        multipliers = torch.tensor([vali_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)
                    pred = pred.detach().cpu() * multipliers
                    true = true.detach().cpu() * multipliers
                else:
                    pred = pred.detach().cpu()
                    true = true.detach().cpu()

                loss = criterion(pred.detach().cpu(), true.detach().cpu())
                total_loss.append(loss.detach().item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data_SKUPOOL(flag='train', scaler=None)
        self.scaler = train_data.scaler
        if not self.args.train_only:
            vali_data, vali_loader = self._get_data_SKUPOOL(flag='val', scaler=train_data.scaler)
            test_data, test_loader = self._get_data_SKUPOOL(flag='test', scaler=train_data.scaler)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        with open(os.path.join(path, "args.json"), 'w') as f:
            json.dump(vars(self.args), f, indent=True)
        scale_statistic = {'mean': train_data.scaler.mean, 'std': train_data.scaler.std}
        with open(os.path.join(path, "scale_statistic.pkl"), 'wb') as f:
            pickle.dump(scale_statistic, f)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        train_loss_epoch = []
        vali_loss_epoch = []

        for epoch in range(self.args.train_epochs):
            time_now = time.time()
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, huase, avgs) in enumerate(train_loader):
                iter_count += 1

                model_optim.zero_grad()
                pred, true = self._process_one_batch(
                    train_data, batch_x, batch_y, self.scaler)

                outputs = pred
                batch_y = true

                outputs = outputs * self.scaler.std[-1] + self.scaler.mean[-1]
                batch_y = batch_y * self.scaler.std[-1] + self.scaler.mean[-1]
                pred = outputs
                true = batch_y

                if self.args.ishuaseavg:
                    if vali_data.isAvgAfter:
                        multipliers = avgs
                    else:

                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))

                        multipliers = torch.tensor([vali_data.huaseavg[h] for h in huase]).to(self.device)
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)

                    pred = pred * multipliers
                    true = true * multipliers
                else:
                    pred = pred.detach().cpu()
                    true = true.detach().cpu()

                loss = criterion(pred, true)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)

            if not self.args.train_only:
                vali_loss = self.vali(vali_data, vali_loader, criterion)
                test_loss = self.vali(test_data, test_loader, criterion)

                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss))
                early_stopping(vali_loss, self.model, path)
            else:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f}".format(
                    epoch + 1, train_steps, train_loss))
                early_stopping(train_loss, self.model, path)

            train_loss_epoch.append(float(train_loss))
            vali_loss_epoch.append(float(vali_loss))

            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)


        loss_df = pd.DataFrame({'Epoch': list(range(1, len(train_loss_epoch) + 1)),
                                'Train Loss': train_loss_epoch,
                                'Vali Loss': vali_loss_epoch})
        loss_df.to_csv(os.path.join(path, 'loss_history.csv'), index=False)
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        state_dict = self.model.module.state_dict() if isinstance(self.model, DataParallel) else self.model.state_dict()
        torch.save(state_dict, path + '/' + 'checkpoint.pth')

        return self.model

    def test(self, setting, save_pred=False, inverse=False, return_metrics=False):
        test_data, test_loader = self._get_data_SKUPOOL(flag='test', scaler=self.scaler)

        self.model.eval()

        preds = []
        trues = []

        instance_num = 0

        total_metrics = {
            'MAE': 0, 'MSE': 0, 'RMSE': 0, 'MAPE': 0,
            'MSPE': 0, 'WAPE': 0, 'sMAPE': 0, 'MRE': 0
        }

        with torch.no_grad():
            for i, (batch_x, batch_y, huase, avgs) in enumerate(test_loader):
                pred, true = self._process_one_batch(
                    test_data, batch_x, batch_y, self.scaler)

                if self.args.ishuaseavg:
                    if test_data.isAvgAfter:
                        multipliers = avgs
                    else:
                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))
                        multipliers = torch.tensor([test_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)

                    pred = torch.tensor(pred)
                    true = torch.tensor(true)
                    pred = pred.cpu() * multipliers
                    true = true.cpu() * multipliers
                    pred = pred.numpy()
                    true = true.numpy()
                    pred = torch.tensor(pred)
                    true = torch.tensor(true)
                else:
                    pred = pred.cpu()
                    true = true.cpu()

                preds.append(pred)
                trues.append(true)

                batch_size = pred.shape[0]
                instance_num += batch_size

                batch_metrics = metric(pred.detach().cpu().numpy(), true.detach().cpu().numpy())


                for key in total_metrics.keys():
                    if batch_metrics[key] is not None:
                        total_metrics[key] += batch_metrics[key] * batch_size


        avg_metrics = {key: total_metrics[key] / instance_num for key in total_metrics.keys()}
        mae = avg_metrics['MAE']
        mse = avg_metrics['MSE']
        rmse = avg_metrics['RMSE']
        mape = avg_metrics['MAPE']
        wape = avg_metrics['WAPE']
        mre = avg_metrics['MRE']

        print('mse:{:.6f}, mae:{:.6f}, mape:{:.6f}, wape:{:.6f}, mre:{:.6f}'.format(mse, mae, mape, wape, mre))


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mre]))
        if save_pred:
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)

        metrics_details = {
            'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape,
            'WAPE': wape, 'MRE': mre
        }
        with open(folder_path + 'metrics_details.json', 'w') as f:
            json.dump(metrics_details, f, indent=4)

        if return_metrics:
            return metrics_details

    def _process_one_batch(self, dataset_object, batch_x, batch_y,  scaler):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        outputs = self.model(batch_x)

        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)
        f_dim = -1 if self.args.features == 'MS' else 0

        outputs = outputs[:, -self.args.out_len:, f_dim:]
        batch_y = batch_y[:, -self.args.out_len:, f_dim:].to(self.device)

        outputs = outputs * scaler.std[-1] + scaler.mean[-1]
        batch_y = batch_y * scaler.std[-1] + scaler.mean[-1]

        return outputs, batch_y

    def _save_skutsp_results(self, setting, metrics):

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        gra_memd_info = {
            'use_gra_memd': self.args.use_gra_memd,
            'gra_top_k': self.args.gra_top_k,
            'memd_imf_num': self.args.memd_imf_num,
            'selected_features': self.args.cols,
            'data_dim': self.args.data_dim
        }

        with open(folder_path + 'gra_memd_info.json', 'w') as f:
            json.dump(gra_memd_info, f, indent=4)

        print("SKUTSP results saved with GRA-MEMD information")
