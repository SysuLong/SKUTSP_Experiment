import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data.data_loader import Dataset_Pred, Dataset_My, Dataset_My_2
from exp.exp_basic import Exp_Basic
import pandas as pd
import matplotlib.pyplot as plt


from models_PGN_MTCN import TPGN, TimeMixer, ModernTCN, PatchTST,iTransformer


from utils.tools import EarlyStopping, adjust_learning_rate, visual, save_to_csv
from utils.metrics import metric,metric2
from torch.utils.data import DataLoader
warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'TPGN': TPGN,
            'iTransformer': iTransformer,


            'TimeMixer': TimeMixer,
            'ModernTCN': ModernTCN,


            'PatchTST': PatchTST,


        }
        if self.args.model == 'MICN':
            e_layers = self.args.e_layers
            model = model_dict[self.args.model].MICN(
                self.args.dec_in,
                self.args.c_out,
                self.args.seq_len,
                self.args.label_len,
                self.args.pred_len,
                self.args.d_model,
                self.args.n_heads,
                self.args.d_layers,
                self.args.dropout,
                self.args.embed,
                self.args.freq,
                self.device,
                self.args.mode,
                self.args.decomp_kernel,
                self.args.conv_kernel,
                self.args.isometric_kernel,
            ).float()
        else:
            model = model_dict[self.args.model].Model(self.args).float()
        print('###### generator parameters:', sum(param.numel() for param in model.parameters()))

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

    def __multi_scale_process_inputs(self, batch_x, batch_x_mark, batch_y, batch_y_mark):
        if self.args.down_sampling_method == 'max':
            down_pool = torch.nn.MaxPool1d(self.args.down_sampling_window, return_indices=False)

        elif self.args.down_sampling_method == 'avg':
            down_pool = torch.nn.AvgPool1d(self.args.down_sampling_window)
        else:
            return batch_x, batch_x_mark, batch_y, batch_y_mark

        batch_x = batch_x.permute(0, 2, 1)
        batch_y = batch_y.permute(0, 2, 1)

        batch_x_ori = batch_x
        batch_y_ori = batch_y
        batch_x_mark_ori = batch_x_mark
        batch_y_mark_ori = batch_y_mark

        batch_x_sampling_list = []
        batch_y_sampling_list = []
        batch_x_mark_list = []
        batch_y_mark_list = []
        batch_x_sampling_list.append(batch_x.permute(0, 2, 1))
        batch_y_sampling_list.append(batch_y.permute(0, 2, 1))
        batch_x_mark_list.append(batch_x_mark)
        batch_y_mark_list.append(batch_y_mark)

        for i in range(self.args.down_sampling_layers):
            batch_x_sampling = down_pool(batch_x_ori)
            batch_y_sampling = batch_y_ori

            batch_x_sampling_list.append(batch_x_sampling.permute(0, 2, 1))
            batch_y_sampling_list.append(batch_y_sampling.permute(0, 2, 1))

            batch_x_mark_list.append(batch_x_mark_ori[:, ::self.args.down_sampling_window, :])
            batch_y_mark_list.append(batch_y_mark_ori)

            batch_x_ori = batch_x_sampling
            batch_y_ori = batch_y_sampling

            batch_x_mark_ori = batch_x_mark_ori[:, ::self.args.down_sampling_window, :]
            batch_y_mark_ori = batch_y_mark_ori

        if self.args.only_use_down_sampling and self.args.down_sampling_layers == 1:
            return batch_x_sampling.permute(0, 2, 1), batch_x_mark[:, ::self.args.down_sampling_window, :],\
                   batch_y_sampling.permute(0, 2, 1), batch_y_mark[:, ::self.args.down_sampling_window, :]

        if self.args.down_sampling_layers == 1 and self.args.pred_down_sampling:
            batch_x = [batch_x.permute(0, 2, 1), batch_x_sampling.permute(0, 2, 1)]
            batch_y = batch_y_sampling.permute(0, 2, 1)
            batch_x_mark = [batch_x_mark, batch_x_mark[:, ::self.args.down_sampling_window, :]]
            batch_y_mark = [batch_y_mark, batch_y_mark[:, ::self.args.down_sampling_window, :]]
        else:
            batch_x = batch_x_sampling_list
            batch_y = batch_y.permute(0, 2, 1)
            batch_x_mark = batch_x_mark_list
            batch_y_mark = batch_y_mark

        return batch_x, batch_x_mark, batch_y, batch_y_mark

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
                        if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                            outputs = self.model(batch_x)
                        elif self.args.model == 'TimeMixer':
                            batch_x, batch_x_mark, batch_y, batch_y_mark =\
                                self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                        outputs = self.model(batch_x)
                    elif self.args.model == 'TimeMixer':
                        batch_x, batch_x_mark, batch_y, batch_y_mark =\
                            self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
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
        vali_data, vali_loader = self._get_data_my(flag='val', scaler=self.scaler)
        test_data, test_loader = self._get_data_my(flag='test', scaler=self.scaler)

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

        epoch_time_all_list = []
        train_losses = []
        vali_losses = []

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            torch.autograd.set_detect_anomaly(getattr(self.args, 'detect_anomaly', False))
            epoch_time_start = time.time()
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
                        if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                            outputs = self.model(batch_x)
                        elif self.args.model == 'TimeMixer':
                            batch_x, batch_x_mark, batch_y, batch_y_mark =\
                                self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                        outputs = self.model(batch_x)
                    elif self.args.model == 'TimeMixer':
                        batch_x, batch_x_mark, batch_y, batch_y_mark =\
                            self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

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

                            multipliers = torch.tensor([vali_data.huaseavg[h] for h in huase]).to(
                                self.device)
                            multipliers = multipliers.unsqueeze(1).unsqueeze(2)


                        pred = pred * multipliers
                        true = true * multipliers
                    else:
                        pred = pred.detach().cpu()
                        true = true.detach().cpu()
                    outputs = pred
                    batch_y = true

                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:

                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)

                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:

                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:

                    loss.backward()
                    model_optim.step()

            epoch_time_end = time.time()
            epoch_time_all = epoch_time_end - epoch_time_start

            epoch_time_all_list.append(epoch_time_all)


            train_loss_epoch = np.mean(train_loss)
            vali_loss_epoch = self.vali(vali_data, vali_loader, criterion)

            train_losses.append(train_loss_epoch)
            vali_losses.append(vali_loss_epoch)


            print("Epoch: {} cost time: {}".format(epoch + 1, epoch_time_all))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)


        loss_df = pd.DataFrame({'Epoch': list(range(1, len(train_losses) + 1)),
                                'Train Loss': train_losses,
                                'Vali Loss': vali_losses})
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

        epoch_time_all_avg = np.mean(epoch_time_all_list)

        return self.model, epoch_time_all_avg

    def test(self, setting, train_time, test=0):
        test_data, test_loader = self._get_data_my(flag='test',scaler=self.scaler)
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            test_time_start = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, huase, avgs) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                            outputs = self.model(batch_x)
                        elif self.args.model == 'TimeMixer':
                            batch_x, batch_x_mark, batch_y, batch_y_mark =\
                                self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                        outputs = self.model(batch_x)
                    elif self.args.model == 'TimeMixer':
                        batch_x, batch_x_mark, batch_y, batch_y_mark =\
                            self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0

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
                if i % 20 == 0:
                    if self.args.model == 'TimeMixer' and self.args.down_sampling_method and self.args.only_use_down_sampling == False and self.args.pred_down_sampling:
                        input = batch_x[-1].detach().cpu().numpy()
                        gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                        pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                        visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
                        save_to_csv(gt, pd, os.path.join(folder_path, str(i) + '.csv'))
                    elif self.args.model == 'TimeMixer' and self.args.down_sampling_method and self.args.only_use_down_sampling == False and self.args.pred_down_sampling == False:
                        input = batch_x[0].detach().cpu().numpy()
                        gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                        pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                        visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
                        save_to_csv(gt, pd, os.path.join(folder_path, str(i) + '.csv'))
                    else:
                        input = batch_x.detach().cpu().numpy()
                        gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                        pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                        visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
                        save_to_csv(gt, pd, os.path.join(folder_path, str(i) + '.csv'))
            test_time_end = time.time()
        test_time = test_time_end - test_time_start
        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe,wape = metric(preds, trues)

        target_dim = -1
        pred_target = preds[..., target_dim]
        true_target = trues[..., 0]
        mae2, mse2, rmse2, mape2, mspe2,wape2,mre = metric2(pred_target, true_target )
        print('mae:{}, mse:{},mape:{},wape:{},mre:{}, train_time:{}, test_time:{}'.format(mae, mse,mape,wape,mre, train_time, test_time))
        print('mae2:{}, mse2:{},mape2:{},wape2:{},mre:{}, train_time:{}, test_time:{}'.format(mae2, mse2, mape2, wape2, mre,
                                                                                          train_time, test_time))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mae:{}, mse:{},mape:{},wape:{}, train_time:{}, test_time:{}'.format(mae, mse,mape,wape,train_time, test_time))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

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


                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                            outputs = self.model(batch_x)
                        elif self.args.model == 'TimeMixer':
                            batch_x, batch_x_mark, batch_y, batch_y_mark =\
                                self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == 'ModernTCN':
                        outputs = self.model(batch_x)
                    elif self.args.model == 'TimeMixer':
                        batch_x, batch_x_mark, batch_y, batch_y_mark =\
                            self.__multi_scale_process_inputs(batch_x, batch_x_mark, batch_y, batch_y_mark)
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
