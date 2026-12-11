import numpy as np

def RSE(pred, true):
    return np.sqrt(np.sum((true-pred)**2)) / np.sqrt(np.sum((true-true.mean())**2))

def CORR(pred, true):
    u = ((true-true.mean(0))*(pred-pred.mean(0))).sum(0)
    d = np.sqrt(((true-true.mean(0))**2*(pred-pred.mean(0))**2).sum(0))
    return (u/d).mean(-1)

def MAE(pred, true):
    return np.mean(np.abs(pred-true))

def MSE(pred, true):
    return np.mean((pred-true)**2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    true_modified = np.where(true < 1, 1, true)
    return np.mean(np.abs((pred - true) / true_modified))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def WAPE(pred, true):
    return np.sum(np.abs(pred - true)) / np.sum(np.abs(true))


def MRE(pred, true):
    """Forecasting utility."""
    valid_mask = ~np.isnan(true) & ~np.isnan(pred) & (true != 0)
    pred_valid = pred[valid_mask]
    true_valid = true[valid_mask]
    if len(true_valid) == 0:
        return np.nan
    return np.mean(np.abs(true_valid - pred_valid) / true_valid)

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    wape = WAPE(pred, true)


    return mae,mse,rmse,mape,mspe,wape


def metric2(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    wape = WAPE(pred, true)
    mre = MRE(pred, true)

    return mae, mse, rmse, mape, mspe, wape, mre
