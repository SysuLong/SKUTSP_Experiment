from data.data_loader import Dataset_My
from data.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Pred, Dataset_My,Dataset_Cross
from exp.exp_basic import Exp_Basic
from models_cross.cross_former import Crossformer
from utils.tools import EarlyStopping, adjust_learning_rate, StandardScaler
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric
import matplotlib.pyplot as plt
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

class Exp_crossformer(Exp_Basic):
    def __init__(self, args):
        super(Exp_crossformer, self).__init__(args)

    def _build_model(self):
        model = Crossformer(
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


    def _get_data_my(self, flag, scaler):
        args = self.args

        data_dict = {
            'custom': Dataset_Cross,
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
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion =  nn.L1Loss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()
        total_loss = []
        with torch.no_grad():
            for i, (batch_x,batch_y, huase, avgs) in enumerate(vali_loader):
                pred, true = self._process_one_batch_my(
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
        train_data, train_loader = self._get_data_my(flag = 'train',scaler=None)
        self.scaler = train_data.scaler
        if not self.args.train_only:
            vali_data, vali_loader = self._get_data_my(flag='val', scaler=train_data.scaler)
            test_data, test_loader = self._get_data_my(flag='test', scaler=train_data.scaler)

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
        criterion =  self._select_criterion()

        train_loss_epoch = []
        vali_loss_epoch = []

        for epoch in range(self.args.train_epochs):
            time_now = time.time()
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x,batch_y, huase, avgs) in enumerate(train_loader):
                iter_count += 1

                model_optim.zero_grad()
                pred, true = self._process_one_batch_my(
                    train_data, batch_x, batch_y,self.scaler)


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

                if (i+1) % 100==0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time()-time_now)/iter_count
                    left_time = speed*((self.args.train_epochs - epoch)*train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch+1, time.time()-epoch_time))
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

            adjust_learning_rate(model_optim, epoch+1, self.args)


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


        best_model_path = path+'/'+'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        state_dict = self.model.module.state_dict() if isinstance(self.model, DataParallel) else self.model.state_dict()
        torch.save(state_dict, path+'/'+'checkpoint.pth')

        return self.model

    def test(self, setting, save_pred = False, inverse = False):
        test_data, test_loader = self._get_data_my(flag='test', scaler=self.scaler)

        self.model.eval()

        preds = []
        trues = []
        metrics_all = []
        instance_num = 0

        with torch.no_grad():
            for i, (batch_x,batch_y, huase, avgs) in enumerate(test_loader):
                pred, true = self._process_one_batch_my(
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
                batch_metric = np.array(metric(pred.detach().cpu().numpy(), true.detach().cpu().numpy())) * batch_size
                metrics_all.append(batch_metric)
                if (save_pred):
                    preds.append(pred.detach().cpu().numpy())
                    trues.append(true.detach().cpu().numpy())

        metrics_all = np.stack(metrics_all, axis = 0)
        metrics_mean = metrics_all.sum(axis = 0) / instance_num


        folder_path = './results/' + setting +'/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe,wape = metrics_mean
        print('mse:{}, mae:{}, mape:{},wape:{}'.format(mse, mae, mape,wape))

        np.save(folder_path+'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        if (save_pred):
            preds = np.concatenate(preds, axis = 0)
            trues = np.concatenate(trues, axis = 0)
            np.save(folder_path+'pred.npy', preds)
            np.save(folder_path+'true.npy', trues)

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
            for i, (batch_x, batch_y, huase, avgs) in enumerate(pred_loader):
                pred, true = self._process_one_batch_my(pred_data, batch_x, batch_y, self.scaler)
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


        else:
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                pred, true = self._process_one_batch(pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                preds.append(pred.detach().cpu().numpy())
                trues.append(true.detach().cpu().numpy())
                batch_xs.append(np.squeeze(batch_x.detach().cpu().numpy()))


        if self.args.data == 'custom':


            allcolors = []
            for i in range(len(batch_xs)):


                color_name = pred_data.getHuase(i)
                riqi = pred_data.getDate(i)
                allcolors.append([color_name, riqi])


                allcolors[-1].extend(preds[i].tolist())
                allcolors[-1].extend(trues[i].tolist())
            df2 = pd.DataFrame(allcolors)
            df2.to_csv(folder_path + 'testresult-crossformer.csv')


        return

    def _process_one_batch(self, dataset_object, batch_x, batch_y, inverse = False):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)

        outputs = self.model(batch_x)

        if inverse:
            outputs = dataset_object.inverse_transform(outputs)
            batch_y = dataset_object.inverse_transform(batch_y)

        return outputs, batch_y

    def _process_one_batch_my(self, dataset_object, batch_x, batch_y,  scaler):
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


    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        self.model.eval()

        preds = []

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
            pred, true = self._process_one_batch(
                pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
            preds.append(pred.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])


        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction-crossformer.npy', preds)

        return


