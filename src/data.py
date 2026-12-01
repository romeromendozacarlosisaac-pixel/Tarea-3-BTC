"""Descarga reproducible de velas spot diarias de Binance, UTC."""
from pathlib import Path
import io
import json
import hashlib
import zipfile
import requests
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START, END = '2018-01-01', '2025-12-31'
BASE = 'https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1d'


def validate(df):
    df = df[['Date', 'Close']].copy()
    df['Date'] = pd.to_datetime(df.Date, utc=True).dt.tz_localize(None).dt.normalize()
    df['Close'] = pd.to_numeric(df.Close, errors='raise')
    df = df.sort_values('Date').reset_index(drop=True)
    if df.Date.duplicated().any() or not np.isfinite(df.Close).all() or (df.Close <= 0).any():
        raise ValueError('Fechas duplicadas o precios inválidos')
    if len(df) < 200 or not df.Date.equals(pd.Series(pd.date_range(df.Date.min(), df.Date.max()))):
        raise ValueError('La serie debe ser diaria, continua y tener al menos 200 filas')
    return df


def download(path=ROOT/'data/dataset.csv'):
    frames = []
    for month in pd.period_range(START, END, freq='M'):
        filename = f'BTCUSDT-1d-{month}.zip'
        url = f'{BASE}/{filename}'
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            raw = pd.read_csv(archive.open(archive.namelist()[0]), header=None)
        timestamp = pd.to_numeric(raw.iloc[:, 0], errors='coerce')
        raw = raw.loc[timestamp.notna()]
        timestamp = timestamp.dropna().astype('int64')
        # Binance spot cambió de milisegundos a microsegundos en 2025.
        millis = np.where(timestamp >= 10**15, timestamp//1000, timestamp)
        frames.append(pd.DataFrame({'Date': pd.to_datetime(millis, unit='ms', utc=True),
                                    'Close': raw.iloc[:, 4].astype(float).to_numpy()}))
    df = validate(pd.concat(frames, ignore_index=True))
    if str(df.Date.min().date()) != START or str(df.Date.max().date()) != END:
        raise ValueError('Cobertura incompleta')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    path.with_suffix('.source.json').write_text(json.dumps({'source': BASE, 'symbol': 'BTCUSDT', 'frequency': '1d', 'start': START, 'end': END, 'rows': len(df), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}, indent=2))
    return df


def features(df):
    df = validate(df)
    df['LogReturn'] = np.log(df.Close).diff()
    df['Volatility'] = df.LogReturn.rolling(30).std(ddof=0)*np.sqrt(365)
    return df


if __name__ == '__main__':
    download()
