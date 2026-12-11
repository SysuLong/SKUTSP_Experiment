
from data.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Pred, Dataset_My
from exp.exp_basic import Exp_Basic
from models_Dlinear import Dlinear
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop, StandardScaler
from utils.metrics import metric

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim

import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import DataLoader
warnings.filterwarnings('ignore')


class Exp_MainDliner(Exp_Basic):
    def __init__(self, args):
        super(Exp_MainDliner, self).__init__(args)

    def _build_model(self):
        model_dict = {


            'DLinear': Dlinear,


        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model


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
            freq = args.freq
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
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):

        criterion = nn.L1Loss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()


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
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data_my(flag='train', scaler=None)
        self.scaler = train_data.scaler
        if not self.args.train_only:
            vali_data, vali_loader = self._get_data_my(flag='val', scaler=train_data.scaler)
            test_data, test_loader = self._get_data_my(flag='test', scaler=train_data.scaler)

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
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)


                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if 'Linear' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)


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
                        true = true* multipliers
                    else:
                        pred = pred.detach().cpu()
                        true = true.detach().cpu()
                    outputs = pred
                    batch_y = true

                    loss = criterion(outputs, batch_y)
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


        loss_df = pd.DataFrame({
            'Epoch': list(range(1, len(train_loss_epoch) + 1)),
            'Train Loss': train_loss_epoch,
            'Vali Loss': vali_loss_epoch
        })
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

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data_my(flag='test', scaler=self.scaler)

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(test_loader):


                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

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
                else:
                    pred = pred.cpu()
                    true = true.cpu()

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            exit()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe,wape,mre = metric(preds, trues)
        print('mse:{}, mae:{}, mape:{},wape:{},mre:{}'.format(mse, mae, mape,wape,mre))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, mape:{},wape:{}'.format(mse, mae, mape,wape))
        f.write('\n')
        f.write('\n')
        f.close()


        np.save(folder_path + 'pred.npy', preds)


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

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()


                pred = outputs * self.scaler.std[-1] + self.scaler.mean[-1]
                true = batch_y * self.scaler.std[-1] + self.scaler.mean[-1]

                if self.args.ishuaseavg:
                    if pred_data.isAvgAfter:
                        multipliers = avgs
                    else:
                        if isinstance(huase, list):
                            huase = list(zip(huase[0], huase[1]))
                        multipliers = torch.tensor([pred_data.huaseavg[h] for h in huase])
                        multipliers = multipliers.unsqueeze(1).unsqueeze(2)

                    pred = torch.tensor(pred)
                    true = torch.tensor(true)
                    pred = pred.cpu() * multipliers
                    true = true.cpu() * multipliers
                    pred = pred.numpy()
                    true = true.numpy()
                else:
                    pred = pred.cpu()
                    true = true.cpu()

                preds.append(pred)
                trues.append(true)
                batch_x_marks.extend(batch_x_mark.cpu())

        if self.args.data == 'custom':


            allcolors = []
            for i in range(len(preds)):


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

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(
                    batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.array(preds)
        preds = np.concatenate(preds, axis=0)
        if (pred_data.scale):
            preds = pred_data.inverse_transform(preds)


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)
        pd.DataFrame(np.append(np.transpose([pred_data.future_dates]), preds[0], axis=1),
                     columns=pred_data.cols).to_csv(folder_path + 'real_prediction.csv', index=False)

        return
