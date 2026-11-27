import numpy as np


def _prepare(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    
    if y_true.size == 0 or y_true.size != y_pred.size:
        raise ValueError("y_true и y_pred должны быть не пустые и одной длины")
    return y_true, y_pred


def my_mse(y_true, y_pred):
    y_true, y_pred = _prepare(y_true, y_pred)
    return np.mean((y_true - y_pred) ** 2)


def my_mae(y_true, y_pred):
    y_true, y_pred = _prepare(y_true, y_pred)
    return np.mean(np.abs(y_true - y_pred))


def my_r2(y_true, y_pred):
    y_true, y_pred = _prepare(y_true, y_pred)
    if y_true.size < 2:
        return np.nan
    
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((y_true - y_true.mean()) ** 2)
    if den == 0:
        return float(num == 0)
    return 1 - num / den


def my_mape(y_true, y_pred):
    y_true, y_pred = _prepare(y_true, y_pred)
    den = np.maximum(np.abs(y_true), np.finfo(float).eps)
    return np.mean(np.abs(y_true - y_pred) / den)
