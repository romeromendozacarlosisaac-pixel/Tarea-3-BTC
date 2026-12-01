import json
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import StandardScaler
from app.api import app, load_bundle


@pytest.fixture(scope='module')
def artifacts(tmp_path_factory):
    from src.model import build
    p=tmp_path_factory.mktemp('artifacts'); meta={}
    for h in (7,14,21,28):
        model=build(7,h,(32,),(False,)); model.save(p/f'model_h{h}.keras')
        joblib.dump({'x':StandardScaler().fit(np.arange(70).reshape(10,7)), 'y':StandardScaler().fit(np.arange(10*h).reshape(10,h))},p/f'scalers_h{h}.joblib')
        meta[str(h)]={'lag':7,'source':'unit_test_untrained'}
    (p/'metadata.json').write_text(json.dumps(meta)); return p


@pytest.fixture
def client(monkeypatch,artifacts):
    monkeypatch.setenv('MODEL_DIR',str(artifacts)); load_bundle.cache_clear()
    return TestClient(app)


@pytest.mark.parametrize('H',[7,14,21,28])
def test_predict(client,H):
    res=client.post('/predict',json={'lags':[20.]*7,'horizon':H})
    assert res.status_code==200
    assert len(res.json()['prediction'])==H
    assert np.isfinite(res.json()['prediction']).all()


def test_invalid(client):
    for data in ({'lags':[1.]*7,'horizon':10},{'lags':[1.]*6,'horizon':7},{'lags':[-1.]*7,'horizon':7}):
        assert client.post('/predict',json=data).status_code==422
    assert client.get('/models').status_code==200
    assert client.get('/health').status_code==200


def test_missing(monkeypatch,tmp_path):
    monkeypatch.setenv('MODEL_DIR',str(tmp_path)); load_bundle.cache_clear()
    client=TestClient(app)
    assert client.get('/health').status_code==503
    assert client.post('/predict',json={'lags':[1.]*7,'horizon':7}).status_code==503
