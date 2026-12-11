import numpy as np
import torch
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


def mase(forecast, actual, naive_error_train):
    """Forecasting utility."""
    if naive_error_train <= 1e-5:
        return np.nan
    mae = np.mean(np.abs(np.asarray(forecast) - np.asarray(actual)))
    return mae / naive_error_train

def sMAPE(forecast, actual):
    """Forecasting utility."""
    forecast = np.asarray(forecast)
    actual = np.asarray(actual)
    n = len(forecast)
    return (200/n) * np.sum(np.abs(forecast - actual) / (np.abs(forecast) + np.abs(actual) + 1e-8))

def MRE(pred, true):
    """Forecasting utility."""
    valid_mask = ~np.isnan(true) & ~np.isnan(pred) & (true != 0)
    pred_valid = pred[valid_mask]
    true_valid = true[valid_mask]
    if len(true_valid) == 0:
        return np.nan
    return np.mean(np.abs(true_valid - pred_valid) / true_valid)


def msis(lower, upper, actual, naive_error_train, alpha=0.05):
    """Forecasting utility."""

    lower = np.asarray(lower).flatten()
    upper = np.asarray(upper).flatten()
    actual = np.asarray(actual).flatten()

    if len(lower) != len(upper) or len(lower) != len(actual):
        raise ValueError("lower, upper and actual must have the same length")


    interval_width = np.sum(upper - lower)


    penalty = 0
    for i in range(len(actual)):
        if actual[i] < lower[i]:
            penalty += (lower[i] - actual[i])
        elif actual[i] > upper[i]:
            penalty += (actual[i] - upper[i])

    return (interval_width + (2 / alpha) * penalty) / (naive_error_train * len(actual))

def WAPE(forecast, actual):
    """Forecasting utility."""
    abs_actual_sum = np.sum(np.abs(actual))
    if abs_actual_sum < 1e-5:
        return np.nan
    return np.sum(np.abs(forecast - actual)) / abs_actual_sum

def relative_error(forecast, actual):
    """Forecasting utility."""
    return np.mean(np.abs((actual - forecast) / actual))

def interval_coverage(y_true, y_pred_lower, y_pred_upper):
    """Forecasting utility."""
    coverage = np.mean((y_true >= y_pred_lower) & (y_true <= y_pred_upper))
    return coverage

def mean_interval_width(y_pred_lower, y_pred_upper):
    """Forecasting utility."""
    return np.mean(y_pred_upper - y_pred_lower)

def interval_score(y_true, y_pred_lower, y_pred_upper, alpha=0.2):
    """Forecasting utility."""
    width = y_pred_upper - y_pred_lower
    penalty_lower = (2/alpha) * np.maximum(y_pred_lower - y_true, 0)
    penalty_upper = (2/alpha) * np.maximum(y_true - y_pred_upper, 0)
    score = width + penalty_lower + penalty_upper
    return np.mean(score)

def metric(pred, true, naive_errors=None):
    """Forecasting utility."""
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    wape = WAPE(pred, true)
    smape = sMAPE(pred, true)
    mre = MRE(pred, true)


    if naive_errors is not None:
        mase_val = mase(pred, true, naive_errors)
    else:
        mase_val = None

    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'MSPE': mspe,
        'WAPE': wape,
        'sMAPE': smape,
        'MASE': mase_val,
        'MRE':mre
    }
