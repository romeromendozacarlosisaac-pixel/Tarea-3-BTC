import numpy as np
from statsmodels.tsa.stattools import bds


def bds_h1(origins, residuals):
    # No unir artificialmente segmentos separados por huecos.
    segments = np.split(np.arange(len(origins)), np.where(np.diff(origins) != 1)[0]+1)
    ix = max(segments, key=len)
    x = np.asarray(residuals)[ix]
    if len(x) < 20 or np.std(x) < 1e-12:
        return np.nan, len(x)
    try:
        _, p = bds(x, max_dim=2)
        return float(np.asarray(p).item()), len(x)
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return np.nan, len(x)


def metrics(y, pred):
    err = y-pred
    mse = np.mean(err**2, axis=0)
    ratio = np.divide(abs(err), abs(y), out=np.full_like(err, np.nan), where=abs(y)>1e-10)
    return {'MAE': np.mean(abs(err), axis=0), 'MSE': mse, 'RMSE': np.sqrt(mse), 'MAPE': 100*np.nanmean(ratio, axis=0)}
