from functools import lru_cache
from pathlib import Path
import json
import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from .schemas import Forecast, TimeSeriesData

app = FastAPI(title='BTC multi-step forecasting', version='1.0.0')
HORIZONS = (7, 14, 21, 28)


def artifact_dir():
    return Path(os.getenv('MODEL_DIR', str(Path(__file__).resolve().parent)))


def prefix(target):
    return '' if target == 'Close' else 'volatility_'


@lru_cache(maxsize=16)
def load_bundle(directory, target, horizon):
    import keras
    p = Path(directory)
    pre = prefix(target)
    model = keras.models.load_model(p / f'{pre}model_h{horizon}.keras', compile=False)
    scalers = joblib.load(p / f'{pre}scalers_h{horizon}.joblib')
    return model, scalers


@app.get('/health')
def health():
    directory = artifact_dir()
    missing = [f'model_h{h}.keras / scalers_h{h}.joblib' for h in HORIZONS
               if not all((directory / f).is_file() for f in (f'model_h{h}.keras', f'scalers_h{h}.joblib'))]
    if missing:
        raise HTTPException(503, detail={'status': 'not_ready', 'missing': missing})
    return {'status': 'ready'}


@app.get('/models')
def models():
    out = {}
    for target in ('Close', 'Volatility'):
        path = artifact_dir() / f'{prefix(target)}metadata.json'
        if path.exists():
            out[target] = json.loads(path.read_text())
    return out


@app.post('/predict', response_model=Forecast)
def predict(data: TimeSeriesData):
    try:
        model, scalers = load_bundle(str(artifact_dir()), data.target, data.horizon)
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise HTTPException(503, 'Modelo no disponible; ejecute el entrenamiento.') from exc
    sx, sy = scalers['x'], scalers['y']
    n = sx.n_features_in_
    if len(data.lags) != n:
        raise HTTPException(422, f'Se esperaban {n} lags, se recibieron {len(data.lags)}')
    x = np.asarray(data.lags, dtype=float).reshape(1, -1)
    if (data.target == 'Close' and (x <= 0).any()) or (data.target == 'Volatility' and (x < 0).any()):
        raise HTTPException(422, 'Lags fuera del dominio de la variable')
    yp = sy.inverse_transform(model.predict(sx.transform(x), verbose=0))[0]
    if len(yp) != data.horizon or not np.isfinite(yp).all():
        raise HTTPException(500, 'Predicción inválida')
    return Forecast(horizon=data.horizon, target=data.target, prediction=yp.tolist())
