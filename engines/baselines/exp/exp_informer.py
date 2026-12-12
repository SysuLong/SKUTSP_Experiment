from data.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Pred, Dataset_My
from exp.exp_basic import Exp_Basic
from models_informer.model import Informer, InformerStack

from utils.tools import EarlyStopping, adjust_learning_rate, StandardScaler
from utils.metrics import metric

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

import os
import time

from sam import SAM

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


class Exp_Informer(Exp_Basic):
    def __init__(self, args):
        super(Exp_Informer, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'informer': Informer,
            'informerstack': InformerStack,
        }
        if self.args.model == 'informer' or self.args.model == 'informerstack':
            e_layers = self.args.e_layers if self.args.model == 'informer' else self.args.s_layers
            model = model_dict[self.args.model](
                self.args.enc_in,
                self.args.dec_in,
                self.args.c_out,
                self.args.seq_len,
                self.args.label_len,
                self.args.pred_len,
                self.args.factor,
                self.args.d_model,
                self.args.n_heads,
                e_layers,
                self.args.d_layers,
                self.args.d_ff,
                self.args.dropout,
                self.args.attn,
                self.args.embed,
                self.args.freq,
                self.args.activation,
                self.args.output_attention,
                self.args.distil,
                self.args.mix,
                self.device
            ).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        args = self.args

        data_dict = {
            'ETTh1': Dataset_ETT_hour,
            'ETTh2': Dataset_ETT_hour,
            'ETTm1': Dataset_ETT_minute,
            'ETTm2': Dataset_ETT_minute,
            'WTH': Dataset_Custom,
            'ECL': Dataset_Custom,
            'Solar': Dataset_Custom,
            'custom': Dataset_My,
            'custom2': Dataset_My,
        }
        Data = data_dict[self.args.data]
        timeenc = 0 if args.embed != 'timeF' else 1

        if flag == 'test':
            shuffle_flag = False;
            drop_last = True;
            batch_size = args.batch_size;
            freq = args.freq
        elif flag == 'pred':
            shuffle_flag = False;
            drop_last = False;
            batch_size = 1;
            freq = args.detail_freq
            if self.args.data != 'custom':
                Data = Dataset_Pred
        else:
            shuffle_flag = True;
            drop_last = True;
            batch_size = args.batch_size;
            freq = args.freq
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            inverse=args.inverse,
            timeenc=timeenc,
            freq=freq,
            cols=args.cols,
            scale=self.args.scale,

        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        return data_set, data_loader

    def _get_data_my(self, flag, scaler):
        args = self.args

        data_dict = {
            'custom': Dataset_My,
        }
        Data = data_dict[self.args.data]
        timeenc = 0 if args.embed != 'timeF' else 1

        if flag == 'test':
            shuffle_flag = False;
            drop_last = True;
            batch_size = args.batch_size;

            freq = args.freq
        elif flag == 'pred':
            shuffle_flag = False;
            drop_last = False;
            batch_size = 1;
            freq = args.detail_freq
            if self.args.data != 'custom':
                Data = Dataset_Pred
        else:
            shuffle_flag = True;
            drop_last = True;
            batch_size = args.batch_size;
            freq = args.freq
        thisscaler = None if flag == 'train' else scaler
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            inverse=args.inverse,
            timeenc=timeenc,
            freq=freq,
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
        if self.args.use_sam:
            base_optimizer = torch.optim.Adam
            model_optim = SAM(self.model.parameters(), base_optimizer=base_optimizer, rho=self.args.rho,
                        lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        else:
            model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=1e-4)

        return model_optim

    def _select_criterion(self):

        criterion = nn.L1Loss()

        return criterion

    def mape_loss(self, output, target):
        """Forecasting utility."""
        target_modified = torch.clamp(target, min=1)
        return torch.mean(torch.abs((target - output) / target_modified)) * 100

    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        total_loss = []
        if self.args.data == 'custom' and self.args.scale:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(vali_loader):
                pred, true = self._process_one_batch_my(vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark,
                                                        self.scaler)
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
                        multipliers = torch.tensor([vali_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)
                    pred = pred.detach().cpu() * multipliers
                    true = true.detach().cpu() * multipliers
                else:
                    pred = pred.detach().cpu()
                    true = true.detach().cpu()


                loss = criterion(pred, true)
                total_loss.append(loss)
        else:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                pred, true = self._process_one_batch(vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                loss = criterion(pred.detach().cpu(), true.detach().cpu())
                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        if self.args.data == 'custom' and self.args.scale:
            train_data, train_loader = self._get_data_my(flag='train', scaler=None)
            vali_data, vali_loader = self._get_data_my(flag='val', scaler=train_data.scaler)
            test_data, test_loader = self._get_data_my(flag='test', scaler=train_data.scaler)
            pred_data, pred_loader = self._get_data_my(flag='pred', scaler=train_data.scaler)
            self.scaler = train_data.scaler
        else:
            train_data, train_loader = self._get_data(flag='train')
            vali_data, vali_loader = self._get_data(flag='val')
            test_data, test_loader = self._get_data(flag='test')
            pred_data, pred_loader = self._get_data(flag='pred')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        train_loss_epoch = []
        vali_loss_epoch = []
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            if self.args.data == 'custom':
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(train_loader):
                    iter_count += 1

                    model_optim.zero_grad()
                    pred, true = self._process_one_batch(
                        train_data, batch_x, batch_y, batch_x_mark, batch_y_mark)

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

                            multipliers = torch.tensor([vali_data.huaseavg[h] for h in huase]).to(
                                self.device)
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

                    if self.args.use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(model_optim)
                        scaler.update()
                    elif self.args.use_sam:
                        loss.backward()
                        model_optim.first_step(zero_grad=True)

                        pred, true = self._process_one_batch(
                            train_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                        loss = criterion(pred, true)

                        loss.backward()
                        model_optim.second_step(zero_grad=True)
                    else:
                        loss.backward()


                        model_optim.step()
            else:
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                    iter_count += 1

                    model_optim.zero_grad()
                    pred, true = self._process_one_batch(
                        train_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                    loss = criterion(pred, true)
                    train_loss.append(loss.item())

                    if (i + 1) % 100 == 0:
                        print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                        speed = (time.time() - time_now) / iter_count
                        left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                        print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                        iter_count = 0
                        time_now = time.time()

                    if self.args.use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(model_optim)
                        scaler.update()
                    else:
                        loss.backward()


                        model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            train_loss_epoch.append(train_loss)
            vali_loss_epoch.append(vali_loss)


            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f} Pred Loss: {5:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss, 0))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)


        loss_df = pd.DataFrame({'Epoch': list(range(1, len(train_loss_epoch) + 1)),
                                    'Train Loss': train_loss_epoch,
                                    'Vali Loss': vali_loss_epoch})
        loss_df.to_csv(os.path.join(path, 'loss_history.csv'), index=False)


        plt.figure(figsize=(8, 5))
        plt.plot(loss_df['Epoch'], loss_df['Train Loss'], label='Train Loss', marker='o')
        plt.plot(loss_df['Epoch'], loss_df['Vali Loss'], label='Validation Loss', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training & Validation Loss Curve')
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(path, 'loss_curve.png'))
        plt.show()
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting):
        if (not hasattr(self, 'scaler')) or self.scaler == None:
            train_data, train_loader = self._get_data_my(flag='pred', scaler=None)
            self.scaler = train_data.scaler

        if self.args.data == 'custom' and self.args.scale:
            test_data, test_loader = self._get_data_my(flag='pred', scaler=self.scaler)

        else:
            test_data, test_loader = self._get_data(flag='pred')


        path = os.path.join(self.args.checkpoints, setting)
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        self.model.eval()

        batch_xs = []
        batch_x_marks = []
        preds = []
        trues = []

        if self.args.data == 'custom' and self.args.scale:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(test_loader):
                pred, true = self._process_one_batch_my(test_data, batch_x, batch_y, batch_x_mark, batch_y_mark,
                                                            self.scaler)
                if self.args.ishuaseavg:
                    if test_data.isAvgAfter:
                        multipliers = avgs
                    else:
                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))
                        multipliers = torch.tensor([test_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)
                    pred = pred.detach().cpu() * multipliers
                    true = true.detach().cpu() * multipliers
                else:
                    pred = pred.detach().cpu()
                    true = true.detach().cpu()


                pred = torch.split(pred, 1, dim=0)
                pred = [t.squeeze(0).numpy() for t in pred]
                preds.extend(pred)
                true = torch.split(true, 1, dim=0)
                true = [t.squeeze(0).numpy() for t in true]
                trues.extend(true)
                batch_x = torch.split(batch_x.detach().cpu(), 1, dim=0)
                batch_x = [t.squeeze(0).numpy() for t in batch_x]
                batch_xs.extend(batch_x)
                batch_x_mark = torch.split(batch_x_mark.detach().cpu(), 1, dim=0)
                batch_x_mark = [t.squeeze(0).numpy() for t in batch_x_mark]
                batch_x_marks.extend(batch_x_mark)
        else:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                pred, true = self._process_one_batch(test_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                preds.append(pred.detach().cpu().numpy())
                trues.append(true.detach().cpu().numpy())
                batch_xs.append(np.squeeze(batch_x.detach().cpu().numpy()))
                batch_x_marks.append(np.squeeze(batch_x_mark.detach().cpu().numpy()))

        preds = np.array(preds)
        trues = np.array(trues)


        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, wape, mre = metric(preds, trues)
        print('mse:{}, mae:{},mape:{},wape:{},mre:{}'.format(mse, mae, mape, wape,mre))

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        if (hasattr(self, 'scaler')) and self.scaler != None:
            open(folder_path + 'scaler.txt', 'w').write(f'mean:{self.scaler.mean},std:{self.scaler.std}')


        return

    def test2(self, setting):
        if self.args.data == 'custom' and self.args.scale:

            folder_path = './results/' + setting + '/'
            if os.path.exists(folder_path + 'scaler.txt'):
                with open(folder_path + 'scaler.txt', 'r') as f:

                    lines = f.readlines()

                    scaler_info = ''.join(lines).replace('\n', '')
                    mean = scaler_info.split(',')[0].split(':')[1].replace('[', '').replace(']', '').split(' ')
                    mean = [float(m) for m in mean if m != '']
                    std = scaler_info.split(',')[1].split(':')[1].replace('[', '').replace(']', '').split(' ')
                    std = [float(s) for s in std if s != '']
                    self.scaler = StandardScaler()
                    self.scaler.mean = mean
                    self.scaler.std = std
            pred_data, pred_loader = self._get_data_my(flag='pred', scaler=self.scaler)
        else:
            pred_data, pred_loader = self._get_data(flag='pred')


        path = os.path.join(self.args.checkpoints, setting)
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        self.model.eval()


        batch_xs = []
        batch_x_marks = []
        preds = []
        trues = []
        if self.args.data == 'custom' and self.args.scale:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(pred_loader):
                pred, true = self._process_one_batch_my(pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark,
                                                            self.scaler)
                if self.args.ishuaseavg:
                    if pred_data.isAvgAfter:
                        multipliers = avgs
                    else:
                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))
                        multipliers = torch.tensor([pred_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)
                    pred = pred.detach().cpu() * multipliers
                    true = true.detach().cpu() * multipliers
                else:
                    pred = pred.detach().cpu()
                    true = true.detach().cpu()
                pred = torch.split(pred, 1, dim=0)
                pred = [t.squeeze(0).numpy() for t in pred]
                preds.extend(pred)
                true = torch.split(true, 1, dim=0)
                true = [t.squeeze(0).numpy() for t in true]
                trues.extend(true)
                batch_x = torch.split(batch_x.detach().cpu(), 1, dim=0)
                batch_x = [t.squeeze(0).numpy() for t in batch_x]
                batch_xs.extend(batch_x)
                batch_x_mark = torch.split(batch_x_mark.detach().cpu(), 1, dim=0)
                batch_x_mark = [t.squeeze(0).numpy() for t in batch_x_mark]
                batch_x_marks.extend(batch_x_mark)


        else:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                pred, true = self._process_one_batch(pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                preds.append(pred.detach().cpu().numpy())
                trues.append(true.detach().cpu().numpy())
                batch_xs.append(np.squeeze(batch_x.detach().cpu().numpy()))
                batch_x_marks.append(np.squeeze(batch_x_mark.detach().cpu().numpy()))

        if self.args.data == 'custom':


            allcolors = []
            for i in range(len(batch_xs)):


                color_name = pred_data.getHuase(i)
                riqi = pred_data.getDate(i)
                allcolors.append([color_name, riqi])
                nextmonth0 = np.round((batch_x_marks[i][-1] + 0.5) * 11 + 1)

                nextmonth1 = nextmonth0 + 1 if nextmonth0 + 1 < 13 else nextmonth0 + 1 - 12
                nextmonth2 = nextmonth0 + 2 if nextmonth0 + 2 < 13 else nextmonth0 + 2 - 12
                nextmonth3 = nextmonth0 + 3 if nextmonth0 + 3 < 13 else nextmonth0 + 3 - 12
                allcolors[-1].extend([nextmonth1, nextmonth2, nextmonth3])
                allcolors[-1].extend(preds[i].tolist())
                allcolors[-1].extend(trues[i].tolist())
            df2 = pd.DataFrame(allcolors)
            df2.to_csv(folder_path + 'testresult.csv')


        return

    def readtestresult(self, setting):

        folder_path = './results/' + setting + '/'
        metrics = np.load(folder_path + 'metrics.npy')
        preds = np.load(folder_path + 'pred.npy')
        trues = np.load(folder_path + 'true.npy')
        temp = preds - trues
        temp2 = np.abs(preds - trues)
        mae = np.mean(np.abs(preds - trues))
        true_modified = np.where(trues < 1, 1, trues)
        temp3 = np.abs((preds - true_modified) / true_modified)
        a = 0

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        self.model.eval()

        preds = []

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
            if self.args.data == 'custom' and self.args.scale:
                pred, true = self._process_one_batch_my(pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark,
                                                        self.scaler)
            else:
                pred, true = self._process_one_batch(pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
            preds.append(pred.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return

    def _process_one_batch(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float()

        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)


        if self.args.padding == 0:
            dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        elif self.args.padding == 1:
            dec_inp = torch.ones([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if self.args.output_attention:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            if self.args.output_attention:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)
        f_dim = -1 if self.args.features == 'MS' else 0
        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

        return outputs, batch_y

    def _process_one_batch_my(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, scaler):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float()

        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)


        if self.args.padding == 0:
            dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        elif self.args.padding == 1:
            dec_inp = torch.ones([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if self.args.output_attention:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            if self.args.output_attention:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)
        f_dim = -1 if self.args.features == 'MS' else 0
        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)




        return outputs, batch_y
